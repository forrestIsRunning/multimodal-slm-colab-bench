import base64
import gzip
import json
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from mm_colab_bench.config import V2_THROUGHPUT_ABLATION_SPECS
from scripts import run_v2_worker as worker


class TestV2Worker(unittest.TestCase):
    def test_remote_resume_rejects_changed_artifacts(self):
        run_id = "v2_tp_qwen3vl8b_eager_seq8"
        with tempfile.TemporaryDirectory() as temp:
            job_dir = Path(temp)
            result, items = worker.artifact_paths(job_dir, run_id)
            result.write_text("{}", encoding="utf-8")
            items.touch()
            done = {
                "signature": "signature",
                "state": "done",
                "artifact_sha256": [worker.sha256_file(path) for path in (result, items)],
            }
            worker.write_status(job_dir, done)
            self.assertEqual(worker.completed_job(job_dir, run_id, "signature"), done)
            result.write_text("corrupted", encoding="utf-8")
            self.assertIsNone(worker.completed_job(job_dir, run_id, "signature"))

    def test_bundle_parts_require_matching_sha256_before_install(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            remote = root / "mmbench_v2"
            remote.mkdir()
            v1_bundle = root / "eval_bundle"
            v1_bundle.mkdir()
            v1_manifest = v1_bundle / "manifest.json"
            v1_manifest.write_text("historical manifest", encoding="utf-8")
            manifest = root / "manifest.json"
            manifest.write_text('{"total_items": 150}', encoding="utf-8")
            source_archive = root / "frozen.tar.gz"
            with tarfile.open(source_archive, "w:gz") as archive:
                archive.add(manifest, arcname="eval_bundle/manifest.json")
            frozen = source_archive.read_bytes()
            chunk1 = remote / "bundle.00.part"
            chunk2 = remote / "bundle.01.part"
            chunk1.write_bytes(frozen[:50])
            chunk2.write_bytes(b"corrupted")
            destination = remote / "frozen.tar.gz"
            v2_bundle = remote / "eval_bundle"
            with (
                patch.object(worker, "REMOTE_ROOT", remote),
                patch.object(worker, "REMOTE_ARCHIVE", destination),
                patch.object(worker, "REMOTE_BUNDLE", v2_bundle),
                patch.object(worker, "ARCHIVE_SHA256", worker.sha256_file(source_archive)),
                patch.object(worker, "MANIFEST_SHA256", worker.sha256_file(manifest)),
                patch.object(worker, "remote_reply"),
            ):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    worker.remote_prepare_bundle(2)
                self.assertFalse(destination.exists())
                self.assertFalse(v2_bundle.exists())

                chunk2.write_bytes(frozen[50:])
                worker.remote_prepare_bundle(2)

            self.assertEqual(destination.read_bytes(), frozen)
            self.assertEqual((v2_bundle / "manifest.json").read_bytes(), manifest.read_bytes())
            self.assertEqual(v1_manifest.read_text(encoding="utf-8"), "historical manifest")
            self.assertFalse(chunk1.exists())
            self.assertFalse(chunk2.exists())

    def test_collect_and_resume_track_a_only_run(self):
        run_id = "v2_tp_qwen3vl8b_eager_seq8"
        config = worker.build_run_config(V2_THROUGHPUT_ABLATION_SPECS[run_id])
        record = {
            "run_id": run_id,
            "run_config": config,
            "hardware": {"gpu_name": "NVIDIA L4"},
            "serving_performance": {"stages": [
                {"stage": stage, "num_ok": 8} for stage in (
                    "concurrency_c1", "concurrency_c4", "concurrency_c8", "concurrency_c16", "concurrency_c32",
                    "resolution_384p", "resolution_768p", "resolution_1280p",
                    "prefix_cache_cold_turn1", "prefix_cache_warm_turns2_4",
                )
            ]},
            "capability_evaluation": None,
        }
        result_bytes = json.dumps(record).encode()

        def encoded_reply(result, items):
            payload = [base64.b64encode(gzip.compress(data)).decode() for data in (result, items)]
            return f"Colab diagnostic\n{worker.REPLY_PREFIX}{json.dumps(payload)}\n"

        with tempfile.TemporaryDirectory() as temp:
            output = Path(temp)
            client = worker.ColabWorker("test-session", output)
            result_path, items_path = worker.artifact_paths(output, run_id)
            bad_items = b'{"id": "unexpected"}\n'
            with patch.object(client, "execute", return_value=encoded_reply(result_bytes, bad_items)):
                with self.assertRaises(ValueError):
                    client.collect(config, output)
            self.assertFalse(result_path.exists())
            self.assertFalse(items_path.exists())

            with patch.object(client, "execute", return_value=encoded_reply(result_bytes, b"")) as execute:
                client.collect(config, output)
            self.assertIn("remote_artifacts", execute.call_args.args[0])
            self.assertEqual(result_path.read_bytes(), result_bytes)
            self.assertEqual(items_path.read_bytes(), b"")

            with patch.object(worker.ColabWorker, "sync_inputs") as sync_inputs:
                self.assertTrue(worker.run_worker("test-session", [config], output, skip_provision=False))
            sync_inputs.assert_not_called()
