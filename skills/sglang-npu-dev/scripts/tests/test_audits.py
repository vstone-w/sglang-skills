import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import audit_graph
import audit_run


def report():
    return {
        "dataset_name": "gpqa_diamond",
        "model_name": "example",
        "num": 198,
        "execution_summary": {
            "requested": 198,
            "succeeded": 198,
            "errored": 0,
            "incomplete": False,
        },
        "metrics": [
            {
                "identity": {"name": "accuracy"},
                "num": 198,
                "num_correct": 181,
                "score": 0.9141,
            }
        ],
    }


def record():
    return dict(
        backend="sglang",
        dataset_name="generated-shared-prefix",
        completed=2,
        max_concurrent_requests=2,
        errors=["", ""],
        input_lens=[10, 10],
        cached_tokens=[8, 8],
        output_lens=[4, 4],
        duration=2,
        total_output_tokens=8,
        total_input_tokens=20,
        output_throughput=4,
        mean_ttft_ms=10,
        mean_tpot_ms=10,
        mean_e2e_latency_ms=40,
    )


def ticks(queues):
    yield "Prefill batch"
    for second, queue in enumerate(queues):
        for rank in range(2):
            yield (
                f"[2026-07-01 12:00:0{second} DP{rank} TP{rank}] Decode batch, "
                f"#running-req: 1, accept len: 4, npu graph: True, "
                f"gen throughput (token/s): {second + rank}, #queue-req: {queue}"
            )


class RunTests(unittest.TestCase):
    def test_missing_request_audit_and_incomplete_report(self):
        data = report()
        self.assertEqual(audit_run.gpqa(data)["request_check"], "unverified")
        data["execution_summary"]["succeeded"] = 197
        with self.assertRaises(ValueError):
            audit_run.gpqa(data)

    def test_request_mismatch_and_duplicates(self):
        r = dict(
            model="example",
            max_completion_tokens=240000,
            temperature=1,
            top_p=1,
            chat_template_kwargs=dict(thinking=True, reasoning_effort="high"),
        )
        hashes = [f"{i:064x}" for i in range(198)]
        ok = audit_run.gpqa(report(), [r] * 198, hashes)
        self.assertEqual(ok["correct"], 181)
        with self.assertRaises(ValueError):
            audit_run.gpqa(report(), [r] * 198, [hashes[0]] * 198)
        with self.assertRaises(ValueError):
            audit_run.gpqa(report(), [r] * 197 + [dict(r, temperature=0)])

    def test_real_workload(self):
        data = record()
        self.assertEqual(
            audit_run.benchmark(data, 2, 10, 4, 8)["uncached_input_tps"], 2
        )
        data["cached_tokens"] = [7, 9]
        with self.assertRaises(ValueError):
            audit_run.benchmark(data, 2, 10, 4, 8)

    def test_only_consecutive_full_intervals(self):
        stats = audit_run.decode_window(ticks([0, 0, 1, 0, 0]), 2, 2)
        self.assertEqual([x["tps"] for x in stats["intervals"]], [3, 9])
        self.assertEqual(stats["decode_tps"], 6)
        with self.assertRaises(ValueError):
            audit_run.decode_window(ticks([0, 1, 0]), 2, 2)
        with self.assertRaises(ValueError):
            audit_run.decode_window(ticks([0, 0]), 3, 2)


class GraphTests(unittest.TestCase):
    @staticmethod
    def sample():
        events = []
        for i, stage in enumerate(["IDLE", "EXTEND", "EXTEND"]):
            events.append(dict(ph="X", pid=2, name=f"step[{stage} bs=1]", ts=i * 100))
            for name, stream, offset in (
                ("MODEL_EXECUTE", 1, 1),
                ("_commit_packed_rows", 4, 2),
                ("MODEL_WAIT_COMPLETE", 1, 30),
            ):
                events.append(
                    dict(
                        ph="X",
                        pid=3,
                        name=name,
                        ts=i * 100 + offset,
                        dur=1,
                        args={"Model Id": 9, "Physic Stream Id": stream},
                    )
                )
        return events

    def test_streams_and_span(self):
        result = audit_graph.analyze({"traceEvents": self.sample()})
        self.assertEqual(result["timed_steps"], 2)
        self.assertEqual(result["graph_streams"], 1)
        self.assertEqual(result["all_streams"], 2)
        self.assertEqual(result["mean_step_span_ms"], 0.03)
        self.assertEqual(result["commit_per_step"], 1)

    def test_mixed_stages_and_incomplete_pairs(self):
        events = self.sample()
        with self.assertRaises(ValueError):
            audit_graph.analyze(events[:-1])
        events[4]["name"] = "step[DECODE bs=1]"
        with self.assertRaises(ValueError):
            audit_graph.analyze(events)


if __name__ == "__main__":
    unittest.main()
