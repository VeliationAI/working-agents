MODEL_AGENT = QwenAgent   # any agent with step(obs, tools), last_action, thought_s

import time
from o1_actions import starter_options
from o1_agent import START_PATIENCE_S, STATIC_DISTANCE, TwoTierAgent
from o1_perception import Scene


class _NoPicker:   # TwoTierAgent calls new_game() on its picker; Gemma decides in step() instead
    def new_game(self):
        pass


class Agent(TwoTierAgent):
    """The start step from o1_agent in front of the starter's Gemma agent (GemmaAgent above)."""
    def __init__(self):
        super().__init__(None, _NoPicker(), options=starter_options())
        self.gemma = MODEL_AGENT()   # the model slot

    def reset_game(self):
        self.last_elapsed = float('inf')
        self._new_game(None)

    def _new_game(self, info):
        super()._new_game(info)
        if getattr(self, 'gemma', None) is not None:
            if hasattr(self.gemma, 'reset_game'):
                self.gemma.reset_game()
            else:
                self.gemma.last_action = 'none'

    def step(self, obs, tools):
        began = time.time()
        la = getattr(obs, 'last_action', None) or {}
        restarted = any(d.get('code') in ('reload', 'relaunch') for d in (la.get('dropped') or []))
        if restarted or obs.elapsed_s < self.last_elapsed or (obs.elapsed_s == self.last_elapsed and not la and self.steps > 0):
            self._new_game(obs.info)
        self.last_elapsed = obs.elapsed_s
        self.steps += 1
        scene = Scene(obs.image)
        self.static_steps = self.static_steps + 1 if (self.last_scene is not None and
                                                      scene.distance(self.last_scene) < STATIC_DISTANCE) else 0
        self.last_scene = scene
        self._menu_state(obs, scene)
        ctl = getattr(self.gemma, 'ctl', None)
        if (self.on_menu and not (ctl is not None and ctl.on) and not getattr(self.gemma, 'turn_hold', False)   # no menu probes while a controller plays
                and (obs.elapsed_s <= PROBE_OPEN_S or coach_reads_menu(getattr(self.gemma, 'notes', '')))):
            option = self._start_candidate(obs)
            if option is not None:
                self.previous = option.label
                self.step_s = time.time() - began
                return self.inputs.play(option, int((obs.info or {}).get('width') or 640), int((obs.info or {}).get('height') or 640), scene, self.world)
            if obs.elapsed_s - self.menu_since < START_PATIENCE_S:
                self.step_s = time.time() - began
                return Action('skip')            # between two candidates: let the last one take effect
        action = self.gemma.step(obs, tools)
        self.previous = self.gemma.last_action
        self.step_s = time.time() - began
        return action

    # what the Play cell prints
    last_action = property(lambda self: self.previous)
    thought_s = property(lambda self: self.step_s)
