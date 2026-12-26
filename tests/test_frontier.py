import json
import subprocess
import sys
import unittest

from zarr_chunk_budget import analyze


def workload():
    return dict(shape=[8], item_bytes=1, candidates=[[1], [2], [4], [8], [1]],
                queries=[dict(start=[0], stop=[3])])


class FrontierTests(unittest.TestCase):
    def test_tradeoff_and_price(self):
        data = workload()
        self.assertNotIn("pareto_chunks", analyze(data))
        for penalty, winner in [(0, [1]), (1, [4])]:
            result = analyze(dict(data, request_penalty_bytes=penalty), frontier=True)
            self.assertEqual(result["pareto_chunks"], [[4], [1]])
            self.assertEqual(result["best"], winner)
            self.assertEqual(len(result["candidates"]), 5)

    def test_ties_and_empty_workload(self):
        self.assertEqual(analyze(dict(workload(), queries=[]), frontier=True)["pareto_chunks"], [[1]])
        self.assertEqual(analyze(dict(workload(), candidates=[]), frontier=True)["pareto_chunks"], [])

    def test_integer_precision(self):
        weight = 2**53 + 1
        data = workload()
        data["queries"][0]["weight"] = weight
        self.assertEqual(analyze(data)["candidates"][0]["score"], weight * 3)

    def test_validation(self):
        for bad in (True, -1, "3", float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                analyze(dict(workload(), request_penalty_bytes=bad))
            data = workload()
            data["queries"][0]["weight"] = bad
            with self.assertRaises(ValueError):
                analyze(data)

    def test_cli(self):
        for queries, code in [(workload()["queries"], 0), [[None], 2], [{}, 2]]:
            run = subprocess.run(
                [sys.executable, "-m", "zarr_chunk_budget", "-", "--frontier"],
                text=True, capture_output=True, input=json.dumps(dict(workload(), queries=queries)),
            )
            self.assertEqual(run.returncode, code)
            self.assertNotIn("Traceback", run.stderr)
            if code == 0:
                self.assertEqual(json.loads(run.stdout)["pareto_chunks"], [[4], [1]])
