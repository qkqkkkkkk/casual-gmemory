"""Offline 2WikiMultiHopQA. Project answer F1/EM, without alias expansion."""
from . import hotpotqa_experiment as qa
from .hotpotqa_experiment import (
    configure_hotpotqa_sampling, load_hotpotqa, resolve_registered_examples, seed_everything,
)

HOTPOTQA_SYSTEM_PROMPT = qa.HOTPOTQA_SYSTEM_PROMPT.replace("HotpotQA", "2WikiMultiHopQA")


def prepare_example(example):
    task = qa.prepare_example(example)
    task["task_main"] = f"2WikiMultiHopQA question: {task['question']}"
    return task


class OfflineHotpotQAEnv(qa.OfflineHotpotQAEnv):
    def feedback(self):
        score, exact, message = super().feedback()
        return score, exact, message.replace("HotpotQA", "2WikiMultiHopQA")
