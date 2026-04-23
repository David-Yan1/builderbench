import os
import numpy as np

_s = 0.04  # cube side length in metres

bridge_3_tasks = {
    # BridgeCube: unrotated base cubes, d = sqrt(5) ≈ 2.236 cube units
    # satisfies 2 < d < 1+sqrt(2); top cube must be 45°-rotated to bridge
    'starts': np.array([
                    [
                        [[0.05, -0.08, 0.02], [0.10, -0.04, 0.02]],
                        [[0.05, -0.02, 0.02], [0.10,  0.02, 0.02]],
                        [[0.05,  0.04, 0.02], [0.10,  0.08, 0.02]],
                    ],
                ]),
    'goals': np.array([
                    [
                        [ np.sqrt(5) / 2 * _s,  0.0,  0.0],
                        [-np.sqrt(5) / 2 * _s,  0.0,  0.0],
                        [ 0.0,                  0.0,  _s ],
                    ],
                ]),
}

bridge_rotated_3_tasks = {
    # BridgeCubeRotatedBase: 45°-rotated base cubes, d = 5/2 = 2.5 cube units
    # satisfies 1+sqrt(2) < d < 2*sqrt(2); top cube must be 45°-rotated to bridge
    'starts': np.array([
                    [
                        [[0.05, -0.08, 0.02], [0.10, -0.04, 0.02]],
                        [[0.05, -0.02, 0.02], [0.10,  0.02, 0.02]],
                        [[0.05,  0.04, 0.02], [0.10,  0.08, 0.02]],
                    ],
                ]),
    'goals': np.array([
                    [
                        [ 5/4 * _s,  0.0,  0.0],
                        [-5/4 * _s,  0.0,  0.0],
                        [ 0.0,       0.0,  _s ],
                    ],
                ]),
}

creative_1_tasks = {
    'starts': np.array([
                    [
                        [[0.05, 0.0, 0.02], [0.1, 0.0, 0.02]]
                    ],

                    [
                        [[0.05, 0.0, 0.02], [0.1, 0.0, 0.02]]
                    ]
                ]),

    'goals': np.array([
                    [   # place cube
                        [0.0, 0.0, 0.0]
                    ],

                    [   # pick cube
                        [0.0, 0.0, 0.08]
                    ]  
                ])
}

creative_2_tasks = {
    'starts': np.array([
                    [
                        [[0.05, -0.04, 0.02], [0.1, -0.04, 0.02]],
                        [[0.05, 0.04, 0.02], [0.1, 0.04, 0.02]],
                    ],

                ]),

    'goals': np.array([
                    [   # stack
                        [0.0, 0.0, 0.0],
                        [0.0, 0.0, 0.04],
                    ],
                    
                ]),

}

creative_3_tasks = {
    'starts': np.array([
                        [
                            [[0.05, -0.08, 0.02], [0.1, -0.08, 0.02]],
                            [[0.05, 0.0, 0.02], [0.1, 0.0, 0.02]],
                            [[0.05, 0.08, 0.02], [0.1, 0.08, 0.02]],
                        ],

                ]),

    'goals' : np.array([
                        [   # stack
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.04],
                            [0.0, 0.0, 0.08],
                        ],
                ]),
}

creative_4_tasks = {
    'starts': np.array([
                        [
                            [[0.05, -0.12, 0.02], [0.1, -0.12, 0.02]],
                            [[0.05, -0.04, 0.02], [0.1, -0.04, 0.02]],
                            [[0.05, 0.04, 0.02], [0.1, 0.04, 0.02]],
                            [[0.05, 0.12, 0.02], [0.1, 0.12, 0.02]],
                        ],
                ]),

    'goals' : np.array([
                        [   # stack                            
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.04],
                            [0.0, 0.0, 0.08],
                            [0.0, 0.0, 0.12],
                        ],
                ]),
}

creative_5_tasks = {
    'starts': np.array([
                        [
                            [[0.05, -0.16, 0.02], [0.1, -0.16, 0.02]],
                            [[0.05, -0.08, 0.02], [0.1, -0.08, 0.02]],
                            [[0.05, 0.0, 0.02], [0.1, 0.0, 0.02]],
                            [[0.05, 0.08, 0.02], [0.1, 0.08, 0.02]],
                            [[0.05, 0.16, 0.02], [0.1, 0.16, 0.02]],
                        ],
                ]),

    'goals': np.array([
                        [   # stack
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.04],
                            [0.0, 0.0, 0.08],
                            [0.0, 0.0, 0.12],
                            [0.0, 0.0, 0.16],
                        ],
                ]),
}

creative_6_tasks = {
    'starts': np.array([
                        [
                            [[0.05, -0.20, 0.02], [0.1, -0.20, 0.02]],
                            [[0.05, -0.12, 0.02], [0.1, -0.12, 0.02]],
                            [[0.05, -0.04, 0.02], [0.1, -0.04, 0.02]],
                            [[0.05, 0.04, 0.02], [0.1, 0.04, 0.02]],
                            [[0.05, 0.12, 0.02], [0.1, 0.12, 0.02]],
                            [[0.05, 0.20, 0.02], [0.1, 0.20, 0.02]],
                        ],
                ]),

    'goals': np.array([

                        [   # stack
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.04],
                            [0.0, 0.0, 0.08],
                            [0.0, 0.0, 0.12],
                            [0.0, 0.0, 0.16],
                            [0.0, 0.0, 0.20],
                        ],
                ]),
}

creative_7_tasks = {
    'starts': np.array([                        
                        [   
                            [[0.05, -0.24, 0.02], [0.1, -0.24, 0.02]],
                            [[0.05, -0.16, 0.02], [0.1, -0.16, 0.02]],
                            [[0.05, -0.08, 0.02], [0.1, -0.08, 0.02]],
                            [[0.05, 0.0, 0.02], [0.1, 0.0, 0.02]],
                            [[0.05, 0.08, 0.02], [0.1, 0.08, 0.02]],
                            [[0.05, 0.16, 0.02], [0.1, 0.16, 0.02]],
                            [[0.05, 0.24, 0.02], [0.1, 0.24, 0.02]],
                        ],
                ]),

    'goals': np.array([

                        [   # stack
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.04],
                            [0.0, 0.0, 0.08],
                            [0.0, 0.0, 0.12],
                            [0.0, 0.0, 0.16],
                            [0.0, 0.0, 0.20],
                            [0.0, 0.0, 0.24],
                        ],
                ]),
}

creative_8_tasks = {
    'starts': np.array([                        
                        [   
                            [[0.05, -0.28, 0.02], [0.1, -0.28, 0.02]],
                            [[0.05, -0.20, 0.02], [0.1, -0.20, 0.02]],
                            [[0.05, -0.12, 0.02], [0.1, -0.12, 0.02]],
                            [[0.05, -0.04, 0.02], [0.1, -0.04, 0.02]],
                            [[0.05, 0.04, 0.02], [0.1, 0.04, 0.02]],
                            [[0.05, 0.12, 0.02], [0.1, 0.12, 0.02]],
                            [[0.05, 0.20, 0.02], [0.1, 0.20, 0.02]],
                            [[0.05, 0.28, 0.02], [0.1, 0.28, 0.02]],
                        ],
                ]),

    'goals': np.array([

                        [   # stack
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.04],
                            [0.0, 0.0, 0.08],
                            [0.0, 0.0, 0.12],
                            [0.0, 0.0, 0.16],
                            [0.0, 0.0, 0.20],
                            [0.0, 0.0, 0.24],
                            [0.0, 0.0, 0.28],
                        ],
                ]),
}

creative_9_tasks = {
    'starts': np.array([                        
                        [   
                            [[0.05, -0.32, 0.02], [0.1, -0.32, 0.02]],
                            [[0.05, -0.24, 0.02], [0.1, -0.24, 0.02]],
                            [[0.05, -0.16, 0.02], [0.1, -0.16, 0.02]],
                            [[0.05, -0.08, 0.02], [0.1, -0.08, 0.02]],
                            [[0.05, 0.0, 0.02], [0.1, 0.0, 0.02]],
                            [[0.05, 0.08, 0.02], [0.1, 0.08, 0.02]],
                            [[0.05, 0.16, 0.02], [0.1, 0.16, 0.02]],
                            [[0.05, 0.24, 0.02], [0.1, 0.24, 0.02]],
                            [[0.05, 0.32, 0.02], [0.1, 0.32, 0.02]],
                        ],
                ]),

    'goals': np.array([

                        [   # stack
                            [0.0, 0.0, 0.0],
                            [0.0, 0.0, 0.04],
                            [0.0, 0.0, 0.08],
                            [0.0, 0.0, 0.12],
                            [0.0, 0.0, 0.16],
                            [0.0, 0.0, 0.20],
                            [0.0, 0.0, 0.24],
                            [0.0, 0.0, 0.28],
                            [0.0, 0.0, 0.32],
                        ],
                ]),
}
    
if __name__ == "__main__":
    _tasks_dir = os.path.join(os.path.dirname(__file__), "tasks")
    np.savez(f"{_tasks_dir}/bridge-3.npz", starts=bridge_3_tasks['starts'], goals=bridge_3_tasks['goals'])
    np.savez(f"{_tasks_dir}/bridge-rotated-3.npz", starts=bridge_rotated_3_tasks['starts'], goals=bridge_rotated_3_tasks['goals'])
    np.savez(f"{_tasks_dir}/creative-1.npz", starts=creative_1_tasks['starts'], goals=creative_1_tasks['goals'])
    np.savez(f"{_tasks_dir}/creative-2.npz", starts=creative_2_tasks['starts'], goals=creative_2_tasks['goals'])
    np.savez(f"{_tasks_dir}/creative-3.npz", starts=creative_3_tasks['starts'], goals=creative_3_tasks['goals'])
    np.savez(f"{_tasks_dir}/creative-4.npz", starts=creative_4_tasks['starts'], goals=creative_4_tasks['goals'])
    np.savez(f"{_tasks_dir}/creative-5.npz", starts=creative_5_tasks['starts'], goals=creative_5_tasks['goals'])
    np.savez(f"{_tasks_dir}/creative-6.npz", starts=creative_6_tasks['starts'], goals=creative_6_tasks['goals'])
    np.savez(f"{_tasks_dir}/creative-7.npz", starts=creative_7_tasks['starts'], goals=creative_7_tasks['goals'])
    np.savez(f"{_tasks_dir}/creative-8.npz", starts=creative_8_tasks['starts'], goals=creative_8_tasks['goals'])
    np.savez(f"{_tasks_dir}/creative-9.npz", starts=creative_9_tasks['starts'], goals=creative_9_tasks['goals'])