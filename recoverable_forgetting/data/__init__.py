"""Data layer: old-ability probes and new-task corpora, both extensible.

Add a probe set::

    @PROBES.register("my_probe")
    def _load(n, seed): -> List[ProbeItem]

Add a new-task corpus::

    @TASKS.register("my_task")
    def _load(n, seed): -> NewTask
"""

from .probes import PROBES, ProbeItem, load_probes
from .tasks import TASKS, NewTask, load_task
from . import classification  # noqa: F401  (registers the CL text-classification benchmark)
from . import trace  # noqa: F401  (registers the TRACE benchmark tasks)
from . import recode  # noqa: F401  (registers interface-recoded / aliased DBpedia)
from . import synthfacts  # noqa: F401  (registers fictional-fact recall tasks)

__all__ = [
    "PROBES",
    "ProbeItem",
    "load_probes",
    "TASKS",
    "NewTask",
    "load_task",
]
