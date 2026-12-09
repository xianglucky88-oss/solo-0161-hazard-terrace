"""Assemble separately owned cohorts without losing subject interval identity."""
from .cohort import Cohort
def combine(shards):
    material=tuple(row for shard in shards for row in shard.rows)
    if len(set(material))!=len(material): raise ValueError('duplicate observation')
    return Cohort(tuple(sorted(material,key=lambda r:(r.subject,r.start,r.stop))))

