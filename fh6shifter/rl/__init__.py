"""Online model-free RL for the FH6 shifter.

Public modules:
    fh6shifter.rl.replay       -- Prioritized replay buffer for shift events
    fh6shifter.rl.ewc          -- Elastic-weight-consolidation anchor + Fisher
    fh6shifter.rl.value_calibration -- Q-head distillation from BC
    fh6shifter.rl.dqn          -- Double DQN training step with BC + EWC
"""
