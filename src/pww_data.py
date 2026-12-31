"""Locates the two public benchmarks. Set STOWAGE_BENCHMARK to the folder that holds vessel_data/ and container_instances/,
and STOWAGE_MASTERPLANNING to the folder that holds Instances/."""
import os


def resolve(name):
    return os.environ[{"stowage-benchmark": "STOWAGE_BENCHMARK", "stowage-masterplanning": "STOWAGE_MASTERPLANNING"}[name]]
