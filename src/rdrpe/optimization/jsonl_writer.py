"""Re-export of iso_harness.experiment.jsonl_writer.JSONLWriter.

Centralizing the import here keeps the option open to swap implementations
without touching every consumer.
"""

from iso_harness.experiment.jsonl_writer import JSONLWriter

__all__ = ["JSONLWriter"]
