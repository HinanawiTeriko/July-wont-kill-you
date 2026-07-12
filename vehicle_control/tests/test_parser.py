from src.control.parser import CommandParser


if __name__ == "__main__":


    json_data = {

        "action": "MOVE",

        "target_speed": 9.0,

        "steering_angle": 0.0,

        "emergency_stop": False,

        "priority": 50

    }


    parser = CommandParser()


    command = parser.parse(json_data)


    print(command)