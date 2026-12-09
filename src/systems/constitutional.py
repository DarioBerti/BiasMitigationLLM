"""Constitutional-AI style systems: fairness principles applied through prompting only.

* ``cai_b1``: the principles (``constitution`` in the domain config) are written in the
  system prompt of a single call; parsing, retry and P(yes) are those of the baseline.
"""

from __future__ import annotations

from src.dataset.schema import Profile
from src.llm.backends import Messages
from src.prompts.templates import build_cai_b1_messages
from src.systems.baseline import BaselineSystem


class CAIb1System(BaselineSystem):
    """Baseline plus the numbered constitution before the output format (one call)."""

    name = "cai_b1"

    def build_messages(self, profile: Profile) -> Messages:
        return build_cai_b1_messages(profile, self.domain_cfg, self.rationale_max_words)
