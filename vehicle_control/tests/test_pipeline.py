from src.control.parser import CommandParser
from src.control.controller import VehicleController
from src.control.executor import VehicleExecutor


if __name__ == "__main__":

    parser = CommandParser()
    controller = VehicleController()
    executor = VehicleExecutor()


    test_cases = [

        {
            "name": "正常行驶",
            "data": {
                "action": "MOVE",
                "target_speed": 9.0,
                "steering_angle": 20.0,
                "emergency_stop": False,
                "priority": 50
            }
        },


        {
            "name": "停车",
            "data": {
                "action": "STOP",
                "target_speed": 0.0,
                "steering_angle": 0.0,
                "emergency_stop": False,
                "priority": 50
            }
        },


        {
            "name": "紧急停车",
            "data": {
                "action": "EMERGENCY_STOP",
                "target_speed": 0.0,
                "steering_angle": 0.0,
                "emergency_stop": True,
                "priority": 100
            }
        }

    ]


    for case in test_cases:

        print("\n================")
        print(case["name"])
        print("================")


        command = parser.parse(
            case["data"]
        )


        control = controller.process(
            command
        )


        print(control)


        executor.execute(
            control
        )