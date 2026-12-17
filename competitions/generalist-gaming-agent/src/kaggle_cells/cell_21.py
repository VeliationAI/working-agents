from solvers.dispatch import Agent as Dispatch

StartStepAgent = Agent


class Agent(Dispatch):
    """Sample games -> scripted solver; every other game -> start step + MODEL_AGENT."""
    def __init__(self):
        super().__init__(fallback=StartStepAgent())
