from beamrl.rl.settings import Route

ROUTES = (
    Route(
        id="crossing",
        preset="blockage",
        x=-92,
        y=4,
        kmh=84,
        ghz=28,
        clusters=4,
        bend=0,
        gps=1.5,
        noise=2,
        probability=0,
        duration=18,
    ),
    Route(
        id="ring",
        preset="random",
        x=-85,
        y=-6,
        kmh=77,
        ghz=28,
        clusters=6,
        bend=-0.003,
        gps=3,
        noise=3,
        probability=0.011,
        duration=17,
    ),
    Route(
        id="avenue-east",
        preset="medium",
        x=-54,
        y=8,
        kmh=48,
        ghz=28,
        clusters=2,
        bend=0,
        gps=0.75,
        noise=1,
        probability=0,
        duration=12,
    ),
    Route(
        id="interstate",
        preset="high",
        x=-147,
        y=-11,
        kmh=132,
        ghz=60,
        clusters=5,
        bend=0.001,
        gps=2,
        noise=3,
        probability=0.008,
        duration=24,
    ),
)


def cases():
    for i, route in enumerate(ROUTES):
        for offset in (0, 1):
            yield route, 510000 + 2 * i + offset


NAMES = {
    "kalman": "Kalman",
    "candidate": "Candidate PPO",
    "matched": "Candidate rules",
    "proposal": "Always propose",
    "hybrid": "Hybrid BeamRL",
    "rules_only": "Hybrid rules",
    "adaptive": "Adaptive BeamRL",
    "bandit": "Contextual bandit",
    "dqn": "DQN",
    "ppo": "PPO",
    "greedy": "Greedy",
    "periodic": "Periodic sweep",
    "oracle": "Oracle (privileged)",
}
