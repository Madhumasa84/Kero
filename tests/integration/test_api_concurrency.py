from __future__ import annotations

import asyncio
import json
import tempfile
import threading
from concurrent.futures import ThreadPoolExecutor

import httpx
import pytest

from corneal_screening.application import api as api_module
from corneal_screening.application.api import create_app


def test_health_remains_responsive_while_analysis_is_running(
    application_config, registry, metadata, png_bytes, monkeypatch
):
    app = create_app(application=application_config, registry=registry)
    original = app.state.runtime.service.analyze
    analysis_started = threading.Event()
    health_served = threading.Event()
    health_during_analysis = []

    def paused_analysis(*args, **kwargs):
        analysis_started.set()
        health_during_analysis.append(health_served.wait(timeout=2))
        return original(*args, **kwargs)

    monkeypatch.setattr(app.state.runtime.service, "analyze", paused_analysis)

    async def run_requests():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            analysis = asyncio.create_task(
                client.post(
                    "/analyze",
                    files={"image": ("capture.png", png_bytes, "image/png")},
                    data={"metadata": json.dumps(metadata.model_dump(mode="json"))},
                )
            )
            assert await asyncio.to_thread(analysis_started.wait, 2)
            try:
                health = await client.get("/health")
                assert health.status_code == 200
            finally:
                health_served.set()
            response = await analysis
            assert response.status_code == 200
            assert response.json()["status"] == "MANUAL_REVIEW"

    asyncio.run(run_requests())

    assert health_during_analysis == [True]


def test_analysis_workers_do_not_process_multiple_images_at_once(
    application_config, registry, metadata, valid_png_path, monkeypatch
):
    runtime = create_app(
        application=application_config, registry=registry
    ).state.runtime
    original = runtime.service.analyze
    first_started = threading.Event()
    second_submitted = threading.Event()
    release_analysis = threading.Event()
    state_lock = threading.Lock()
    active = 0
    maximum_active = 0

    def held_analysis(*args, **kwargs):
        nonlocal active, maximum_active
        with state_lock:
            active += 1
            maximum_active = max(maximum_active, active)
        first_started.set()
        try:
            assert release_analysis.wait(timeout=2)
            return original(*args, **kwargs)
        finally:
            with state_lock:
                active -= 1

    monkeypatch.setattr(runtime.service, "analyze", held_analysis)

    def submit_second():
        second_submitted.set()
        return runtime.analyze(valid_png_path, metadata, include_overlays=False)

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(
            runtime.analyze, valid_png_path, metadata, include_overlays=False
        )
        try:
            assert first_started.wait(timeout=2)
            second = executor.submit(submit_second)
            assert second_submitted.wait(timeout=2)
        finally:
            release_analysis.set()
        assert first.result(timeout=2).status.value == "MANUAL_REVIEW"
        assert second.result(timeout=2).status.value == "MANUAL_REVIEW"

    assert maximum_active == 1


def test_full_queue_rejects_request_before_reading_upload_and_recovers(
    application_config, registry, metadata, png_bytes, monkeypatch
):
    app = create_app(
        application=application_config.model_copy(update={"max_pending_analyses": 1}),
        registry=registry,
    )
    original = app.state.runtime.service.analyze
    started = threading.Event()
    release = threading.Event()

    def held_analysis(*args, **kwargs):
        started.set()
        assert release.wait(timeout=5)
        return original(*args, **kwargs)

    monkeypatch.setattr(app.state.runtime.service, "analyze", held_analysis)

    async def unread_upload():
        pytest.fail("a rejected upload must not be parsed")
        yield b"unused"

    async def run_requests():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            upload = {
                "files": {"image": ("capture.png", png_bytes, "image/png")},
                "data": {"metadata": metadata.model_dump_json()},
            }
            first = asyncio.create_task(client.post("/analyze", **upload))
            try:
                assert await asyncio.to_thread(started.wait, 3)
                rejected = await client.post("/analyze", content=unread_upload())
                assert rejected.status_code == 503
                assert rejected.json()["code"] == "ANALYSIS_BUSY"
                assert rejected.headers["retry-after"] == "1"
                assert rejected.headers["cache-control"] == "no-store"
            finally:
                release.set()
            assert (await first).status_code == 200
            recovered = await client.post("/analyze", **upload)
            assert recovered.status_code == 200
            assert recovered.headers["cache-control"] == "no-store"

    asyncio.run(run_requests())


@pytest.mark.parametrize("analysis_raises", [False, True])
def test_cancelled_request_keeps_its_image_until_the_worker_finishes(
    application_config, registry, metadata, png_bytes, monkeypatch, analysis_raises
):
    app = create_app(application=application_config, registry=registry)
    original = app.state.runtime.service.analyze
    analysis_started = threading.Event()
    release_analysis = threading.Event()
    analysis_finished = threading.Event()
    cleanup_finished = threading.Event()
    worker_paths = []
    worker_saw_image = []

    def paused_analysis(image_path, *args, **kwargs):
        worker_paths.append(image_path)
        analysis_started.set()
        try:
            assert release_analysis.wait(timeout=3)
            worker_saw_image.append(image_path.exists())
            if analysis_raises:
                raise RuntimeError("simulated analysis failure")
            return original(image_path, *args, **kwargs)
        finally:
            analysis_finished.set()

    monkeypatch.setattr(app.state.runtime.service, "analyze", paused_analysis)
    original_cleanup = tempfile.TemporaryDirectory.cleanup

    def observed_cleanup(directory):
        original_cleanup(directory)
        cleanup_finished.set()

    monkeypatch.setattr(tempfile.TemporaryDirectory, "cleanup", observed_cleanup)

    async def run_request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            request = asyncio.create_task(
                client.post(
                    "/analyze",
                    files={"image": ("capture.png", png_bytes, "image/png")},
                    data={"metadata": json.dumps(metadata.model_dump(mode="json"))},
                )
            )
            try:
                assert await asyncio.to_thread(analysis_started.wait, 2)
                request.cancel()
                await asyncio.sleep(0)
                request.cancel()
                await asyncio.sleep(0)
                assert worker_paths[0].exists()
            finally:
                release_analysis.set()
                with pytest.raises(asyncio.CancelledError):
                    await request
                assert await asyncio.to_thread(analysis_finished.wait, 2)
                assert await asyncio.to_thread(cleanup_finished.wait, 2)

    asyncio.run(run_request())

    assert worker_saw_image == [True]
    assert not worker_paths[0].parent.exists()


def test_cancelled_request_cleans_up_before_a_pending_worker_starts(
    application_config, registry, metadata, png_bytes, monkeypatch
):
    app = create_app(application=application_config, registry=registry)
    original_threadpool = api_module.run_in_threadpool
    worker_pending = threading.Event()
    release_worker = threading.Event()
    worker_finished = threading.Event()
    worker_paths = []
    worker_errors = []

    def deferred_worker(function, *args, **kwargs):
        worker_paths.append(function.__self__.path)
        worker_pending.set()
        try:
            assert release_worker.wait(timeout=3)
            return function(*args, **kwargs)
        except RuntimeError as exc:
            worker_errors.append(exc)
        finally:
            worker_finished.set()

    async def delayed_threadpool(function, *args, **kwargs):
        return await original_threadpool(deferred_worker, function, *args, **kwargs)

    def disallow_analysis(*args, **kwargs):
        pytest.fail("a released upload must never reach the analysis service")

    monkeypatch.setattr(api_module, "run_in_threadpool", delayed_threadpool)
    monkeypatch.setattr(app.state.runtime.service, "analyze", disallow_analysis)

    async def run_request():
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://test"
        ) as client:
            request = asyncio.create_task(
                client.post(
                    "/analyze",
                    files={"image": ("capture.png", png_bytes, "image/png")},
                    data={"metadata": json.dumps(metadata.model_dump(mode="json"))},
                )
            )
            try:
                assert await asyncio.to_thread(worker_pending.wait, 2)
                request.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await request
                assert not worker_paths[0].parent.exists()
            finally:
                release_worker.set()
                assert await asyncio.to_thread(worker_finished.wait, 2)

    asyncio.run(run_request())

    assert len(worker_errors) == 1
