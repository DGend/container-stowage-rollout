"""Locates the public benchmark. Set STOWAGE_BENCHMARK to the folder that holds vessel_data/ and container_instances/."""
import os


def resolve(name):
    assert name == "stowage-benchmark", name
    return os.environ["STOWAGE_BENCHMARK"]
