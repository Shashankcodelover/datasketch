from unittest.mock import AsyncMock, MagicMock

import pytest

from datasketch import storage as sync_storage
from datasketch.aio import storage as aio_storage

pytestmark = pytest.mark.skipif(
    aio_storage.redis is None or aio_storage.RedisStorage is None,
    reason="redis.asyncio>=4.2.0rc1 is required for async Redis storage tests",
)

STORAGE_CONFIG_REDIS = {
    "type": "aioredis",
    "redis": {"host": "localhost", "port": 6379},
}


def _patch_redis(monkeypatch):
    events = []
    clients = []

    def make_sync_client(**kwargs):
        client = MagicMock()
        client.connection_pool = object()
        client.response_callbacks = {}
        return client

    def make_async_client(**kwargs):
        index = len(clients)
        client = MagicMock()
        client.connection_pool = object()
        client.response_callbacks = {}

        async def aclose():
            events.append(("aclose", index))

        client.aclose = AsyncMock(side_effect=aclose)
        clients.append(client)
        events.append(("create", index))
        return client

    def make_buffer(connection_pool, response_callbacks, transaction, buffer_size, shard_hint=None):
        index = len(clients) - 1
        buf = MagicMock()
        buf.buffer_size = buffer_size

        async def execute():
            events.append(("execute", index))
            return []

        buf.execute = AsyncMock(side_effect=execute)
        return buf

    monkeypatch.setattr(sync_storage.redis, "Redis", make_sync_client)
    monkeypatch.setattr(sync_storage, "RedisBuffer", lambda *args, **kwargs: MagicMock())
    monkeypatch.setattr(aio_storage.redis, "Redis", make_async_client)
    monkeypatch.setattr(aio_storage, "AsyncRedisBuffer", make_buffer)
    return events, clients


@pytest.mark.parametrize(
    "storage_cls_name",
    ["AsyncRedisListStorage", "AsyncRedisSetStorage"],
)
async def test_empty_buffer_closes_previous_client(monkeypatch, storage_cls_name):
    """empty_buffer() must close the old Redis client before replacing it."""
    events, clients = _patch_redis(monkeypatch)
    storage_cls = getattr(aio_storage, storage_cls_name)
    storage = storage_cls(STORAGE_CONFIG_REDIS, name=b"test_storage")
    first_client = storage._redis
    first_buffer = storage._buffer

    await storage.empty_buffer()

    assert first_buffer.execute.await_count == 1
    assert first_client.aclose.await_count == 1
    assert storage._redis is not first_client
    assert storage._redis.aclose.await_count == 0
    assert storage._name == b"test_storage"
    assert events == [("create", 0), ("execute", 0), ("aclose", 0), ("create", 1)]

    second_client = storage._redis
    await storage.empty_buffer()

    assert second_client.aclose.await_count == 1
    assert storage._redis is not second_client
    assert storage._redis.aclose.await_count == 0

    await storage.close()
    assert len(clients) == 3
    assert all(client.aclose.await_count == 1 for client in clients)


async def test_empty_buffer_leaves_client_open_on_execute_error(monkeypatch):
    """If buffer execution fails, empty_buffer() must not close or replace the client."""
    _events, _clients = _patch_redis(monkeypatch)
    storage = aio_storage.AsyncRedisListStorage(STORAGE_CONFIG_REDIS, name=b"test_storage")
    first_client = storage._redis
    storage._buffer.execute = AsyncMock(side_effect=RuntimeError("flush failed"))

    with pytest.raises(RuntimeError, match="flush failed"):
        await storage.empty_buffer()

    assert first_client.aclose.await_count == 0
    assert storage._redis is first_client


@pytest.mark.parametrize("storage_cls_name", ["AsyncRedisListStorage", "AsyncRedisSetStorage"])
@pytest.mark.parametrize("decode_responses", [False, True])
async def test_redis_clear_deletes_entries_and_handles_decode_responses(
    monkeypatch, storage_cls_name, decode_responses
):
    """_clear() must remove child keys and the directory hash, using a binary pool if decode_responses=True."""
    _events, _clients = _patch_redis(monkeypatch)
    storage_cls = getattr(aio_storage, storage_cls_name)
    storage = storage_cls(STORAGE_CONFIG_REDIS, name=b"test_storage")
    storage._redis.connection_pool = MagicMock(
        connection_kwargs={"decode_responses": decode_responses},
        connection_class=object,
    )

    storage._redis.hscan = AsyncMock(side_effect=[(1, {b"k1": b"test_storagek1"}), (0, {b"k2": b"test_storagek2"})])
    storage._redis.delete = AsyncMock()

    created_binary_clients = []
    if decode_responses:
        binary_pool = MagicMock()
        binary_pool.disconnect = AsyncMock()
        binary_client = MagicMock()
        binary_client.hscan = AsyncMock(
            side_effect=[(1, {b"k1": b"test_storagek1"}), (0, {b"k2": b"test_storagek2"})]
        )
        binary_client.delete = AsyncMock()
        binary_client.aclose = AsyncMock()
        created_binary_clients.append((binary_pool, binary_client))
        monkeypatch.setattr(aio_storage.redis, "ConnectionPool", lambda **kwargs: binary_pool)
        monkeypatch.setattr(aio_storage.redis, "Redis", lambda **kwargs: binary_client)

    await storage._clear()

    if decode_responses:
        binary_pool, binary_client = created_binary_clients[0]
        assert binary_client.hscan.await_count == 2
        assert binary_client.delete.await_args_list == [
            ((b"test_storagek1",), {}),
            ((b"test_storagek2",), {}),
            ((b"test_storage",), {}),
        ]
        binary_client.aclose.assert_awaited_once()
        binary_pool.disconnect.assert_awaited_once()
        storage._redis.delete.assert_not_called()
    else:
        assert storage._redis.hscan.await_count == 2
        assert storage._redis.delete.await_args_list == [
            ((b"test_storagek1",), {}),
            ((b"test_storagek2",), {}),
            ((b"test_storage",), {}),
        ]
    await storage.close()


@pytest.mark.parametrize("storage_cls_name", ["AsyncMongoListStorage", "AsyncMongoSetStorage"])
async def test_mongo_clear_deletes_collection_documents(monkeypatch, storage_cls_name):
    """Async Mongo storages must clear only their own collection via delete_many({})."""
    if aio_storage.motor is None:
        pytest.skip("motor is not installed")
    collection = MagicMock()
    collection.create_index = MagicMock()
    collection.delete_many = AsyncMock()
    db = MagicMock()
    db.get_collection = MagicMock(return_value=collection)
    client = MagicMock()
    client.get_default_database = MagicMock(return_value=db)
    monkeypatch.setattr(aio_storage.motor.motor_asyncio, "AsyncIOMotorClient", MagicMock(return_value=client))

    storage_cls = getattr(aio_storage, storage_cls_name)
    storage = storage_cls({"type": "aiomongo", "mongo": {"host": "localhost", "port": 27017}}, name="idx_a")
    await storage._clear()
    collection.delete_many.assert_awaited_once_with({})
