import math
import time
import csv

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose2D
from std_msgs.msg import Float32MultiArray

from robot_control.path_planning import PathPlan
# Motion settings
INTRINSTIC_CALIBRATION_MATRIX = np.array([
    [0.565034, 0.733764],
    [-4.08242, 3.82298]
])
MAX_MOTOR_COMMAND = 0.5
DRIVE_SPEED = 0.2
TURN_SPEED = 3.0
POSITION_TOLERANCE = 0.1
HEADING_TOLERANCE = 0.2
MAX_DRIVE_SEGMENT = 0.20

# Localization search settings
SEARCH_INITIAL_PAUSE = 2.0
SEARCH_ROTATION_TIME = 0.10
SEARCH_PAUSE = 3.0

CALLBACK_FREQUENCY = 0.05
REPORT_PERIOD = 0.5

#robot settings:
ROBOT_RADIUS = 0.10

OFFSET = (0.5, 0.5, 0)

# Wall points for roomba
WALL_B = 0.25
WALL_T = 2.25
WALL_L = 2.5
WALL_R = 0.25
CW = 0.17
THRESHOLD_TO_CONVG = 0.1

def wrap_angle(angle):
    return (angle + math.pi) % (2 * math.pi) - math.pi


class MovementController(Node):
    def __init__(self):
        '''
        Publishes L,R to motor_commands topic
        Subscribes to robot_pose 
        '''
    
        super().__init__('movement_controller_node')
        

        self.publisher = self.create_publisher(
            Float32MultiArray, 'motor_commands', 10)
        
        self.create_subscription(
            Pose2D, '/robot_pose', self.update_pose, 10)
       
        '''with open('./waypoint_2.txt') as file:
            self.waypoints = [
                (
                    x + OFFSET[0],
                    y + OFFSET[1],
                    theta + OFFSET[2]
                )
                for line in file if line.strip()
                    for x, y, theta in [map(float, line.split(','))]
            ]'''
        #self.pathplanning = PathPlan()
        #self.waypoints = self.pathplanning.get_shortest_path()
        #self.waypoints = self.pathplanning.get_max_safety()

        # intial set of waypoints
        
        self.waypoint_index = 1  # Waypoint 0 is the starting position
        self.loop_iteration = 0  # counts how many squares you've done
        self.waypoints = self.generate_waypoints()
        self.get_logger().info(f"INITIAL WAYPOINTS  = {self.waypoints}")
        self.pose = None
        self.pose_time = 0.0
        self.used_pose_time = 0.0
        self.total_linear_distance_travelled = 0
        self.total_angular_distance_travelled  = 0

        self.pause_until = None
      

        # (linear speed, angular speed, end time, movement_description)
        self.movement = None

        # (search phase, phase start time)
        self.search = None

        self.create_timer(CALLBACK_FREQUENCY, self.move)

        # 2D Trajectory history
        self.position_history = []
        self.position_estimate = OFFSET
        self.last_logged_pose_time = 0.0
        self.create_timer(CALLBACK_FREQUENCY, self.report_position_history)

        self.position_reached = False
        self.has_converged = False
        self.has_finished = False


        # LOG: Controller initialization
        self.get_logger().info(
            f'[START] {len(self.waypoints)} waypoints loaded | '
            f'Drive speed={DRIVE_SPEED:.2f}m/s | '
            f'Turn speed={TURN_SPEED:.2f}rad/s'
        )

    def update_pose(self, message):
        '''
        Find what the pose it as save it to self.pose (as a class variable so we can access it when we adjust robot movement)
        '''
        self.pose = (message.x, message.y, message.theta)
        self.pose_time = time.monotonic()

    def report_position_history(self):
        now = time.monotonic()
        if self.movement:
            (_, _, v, w, start_time, duration,
            starting_pose, _) = self.movement
            dt = min(max(now - start_time, 0.0), duration)
            x, y, theta = starting_pose
            # Estimate position during open-loop movement
            x += v * dt * math.cos(theta)
            y += v * dt * math.sin(theta)
            theta = wrap_angle(theta + w * dt)
            self.position_history.append(
                (now, x, y, theta, "predicted")
            )
        elif self.pose is not None and self.pose_time > self.last_logged_pose_time:
            # Record new AprilTag-based pose
            self.position_history.append(
                (self.pose_time, *self.pose, "localized")
            )
            self.last_logged_pose_time = self.pose_time

    def save_trajectory(self):
        with open("trajectory.csv", "w", newline="") as file:
            writer = csv.writer(file)

            writer.writerow(["time", "x", "y", "theta", "source"])
            writer.writerows(self.position_history)

        self.get_logger().info(
            f"Saved {len(self.position_history)} trajectory points"
        )

    def command(self, linear_speed, angular_speed):
        left, right = np.linalg.solve(
            INTRINSTIC_CALIBRATION_MATRIX, [linear_speed, angular_speed])

        scale = max(
            1.0,
            abs(left) / MAX_MOTOR_COMMAND,
            abs(right) / MAX_MOTOR_COMMAND
        )

        self.publisher.publish(Float32MultiArray(
            data=[float(left / scale), float(right / scale)]))

        return linear_speed / scale, angular_speed / scale

    def create_movement(self, linear_speed, angular_speed, amount,starting_pose, movement_description):
        actual_linear, actual_angular = self.command(
            linear_speed, angular_speed)

        actual_speed = abs(
            actual_linear if linear_speed != 0 else actual_angular)

        duration = amount / max(actual_speed, 1e-6)
        movement_start_time = time.monotonic()
        self.movement = (
            linear_speed, angular_speed, actual_linear, actual_angular, movement_start_time, duration, starting_pose, movement_description)

        # LOG: Movement command and calibration output
        left, right = np.linalg.solve(
            INTRINSTIC_CALIBRATION_MATRIX, [linear_speed, angular_speed])

        scale = max(
            1.0,
            abs(left) / MAX_MOTOR_COMMAND,
            abs(right) / MAX_MOTOR_COMMAND
        )

        self.get_logger().info(
            f'[MOVE START] {movement_description} | '
            f'Amount={amount:.3f}{"m" if linear_speed != 0 else "rad"} | '
            f'Duration={duration:.2f}s | '
            f'v={actual_linear:+.3f}m/s | '
            f'w={actual_angular:+.3f}rad/s | '
            f'L={left / scale:+.3f}, R={right / scale:+.3f}'
        )
    def generate_waypoints(self):
        i = self.loop_iteration

        return [
            (WALL_B + max(0, i-1)*CW, WALL_R + i*CW, -np.pi/2),
            (WALL_T - i*CW, WALL_R + i*CW, 0),
            (WALL_T - i*CW, WALL_L - i*CW, np.pi/2),
            (WALL_B + i*CW, WALL_L - i*CW, -np.pi)
        ]
    def reached_level_coverage(self):
        assert self.pose, f'No robot pose to establish whether robot has reached the center'
        waypoints_overlap = self.waypoints[3][0] >= self.waypoints[2][0] or self.waypoints[0][1] >= self.waypoints[3][1]
        return math.dist(self.pose[:2], self.waypoints[0][:2]) <= THRESHOLD_TO_CONVG or waypoints_overlap
            
    def move(self):
        """Run short open-loop movements, then wait for a new localization pose."""
        now = time.monotonic()

        if self.has_finished:
            self.command(0.0, 0.0)
            return

        if self.has_converged and self.waypoint_index == 1:
            self.has_finished = True
            self.command(0.0, 0.0)

            self.get_logger().info(f"Trajectory: {self.position_history}")
            self.get_logger().info(f"Total linear distance travelled: {self.total_linear_distance_travelled}")
            self.get_logger().info(f"Total angular distance travelled: {self.total_angular_distance_travelled}")

            self.save_trajectory()
            self.get_logger().info("Coverage complete")
            return
            
        
        if self.pause_until and now < self.pause_until:
            self.command(0.0, 0.0)
            return

        if self.movement:
            (
                linear_speed,
                angular_speed,
                actual_linear,
                actual_angular,
                movement_start_time,
                duration,
                starting_pose,
                movement_description,
            ) = self.movement

            if now < movement_start_time + duration:
                self.command(linear_speed, angular_speed)
                return

            self.command(0.0, 0.0)

            distance = actual_linear * duration
            heading_change = actual_angular * duration
            start_x, start_y, start_heading = starting_pose

            self.total_linear_distance_travelled += abs(distance)
            self.total_angular_distance_travelled += abs(heading_change)
            self.position_estimate = (
                start_x + distance * math.cos(start_heading),
                start_y + distance * math.sin(start_heading),
                wrap_angle(start_heading + heading_change),
            )

            self.movement = None
            self.used_pose_time = self.pose_time
            self.search = None

            self.get_logger().info(
                f'[MOVE END] {movement_description} completed | '
                'Waiting for a new AprilTag pose'
            )
            return

        if self.waypoint_index >= len(self.waypoints): # once it's reached waypoint 3 
            #self.command(0.0, 0.0)
            self.get_logger().info(f"Total linear distance travelled: {self.total_linear_distance_travelled}")
            self.get_logger().info(f"Total angular distance travelled: {self.total_angular_distance_travelled}")
            self.loop_iteration += 1 #head back to the region you started in (along the L,B border)
            self.waypoint_index = 0

            #save position as soon as you finish the loop just as you're going to go back to waypoint 0 as some value called pos_at_end_of_loop
            assert self.pose, f'There is no robot pose to establish if it has converged to the center of the room'
            self.pos_at_end_of_loop = self.pose[:2]
            self.waypoints = self.generate_waypoints()
            
            self.has_converged = self.reached_level_coverage()
                                
        if self.pose is not None and self.pose_time > self.used_pose_time:
            self.used_pose_time = self.pose_time
            self.search = None

            current_x, current_y, current_heading = self.pose

            goal_x, goal_y, goal_heading = self.waypoints[self.waypoint_index]
        
            dx = goal_x - current_x
            dy = goal_y - current_y
            distance_remaining = math.hypot(dx, dy)

            desired_heading = math.atan2(dy, dx)
            heading_error = wrap_angle(desired_heading - current_heading)
            final_heading_error = wrap_angle(goal_heading - current_heading)

            self.get_logger().info(
                f'[POSE] WP {self.waypoint_index} | '
                f'Robot=({current_x:.3f}, {current_y:.3f}, '
                f'{math.degrees(current_heading):+.1f}deg) | '
                f'Target=({goal_x:.3f}, {goal_y:.3f}, '
                f'{math.degrees(goal_heading):+.1f}deg)'
            )

            self.get_logger().info(
                f'[ERROR] Distance={distance_remaining:.3f}m | '
                f'Desired direction={math.degrees(desired_heading):+.1f}deg | '
                f'Heading error={math.degrees(heading_error):+.1f}deg | '
                f'Final heading error={math.degrees(final_heading_error):+.1f}deg'
            )

            if distance_remaining <= POSITION_TOLERANCE:
                self.position_reached = True

            self.get_logger().info(
                f'[WP {self.waypoint_index}] '
                f'position_reached={self.position_reached} '
                f'distance={distance_remaining:.3f} '
                f'heading_error={math.degrees(heading_error):+.1f}deg '
                f'final_heading_error={math.degrees(final_heading_error):+.1f}deg'
            )

            if self.position_reached:
                if abs(final_heading_error) <= HEADING_TOLERANCE:
                    self.command(0.0, 0.0)
                    self.get_logger().info(
                        f'[WAYPOINT REACHED] {self.waypoint_index}'
                    )
                    self.waypoint_index += 1
                    
                    self.position_reached = False
                else:
                    self.create_movement(
                        0.0,
                        math.copysign(TURN_SPEED, final_heading_error),
                        abs(final_heading_error),
                        self.pose,
                        'FINAL TURN',
                    )
            elif abs(heading_error) > HEADING_TOLERANCE:
                self.create_movement(
                    0.0,
                    math.copysign(TURN_SPEED, heading_error),
                    abs(heading_error),
                    self.pose,
                    'TURN',
                )
            else:
                self.create_movement(
                    DRIVE_SPEED,
                    0.0,
                    min(distance_remaining, MAX_DRIVE_SEGMENT),
                    self.pose,
                    'DRIVE',
                )

            return

        # There is no new pose. Alternate between waiting and rotating.
        if self.search is None:
            self.search = ('INITIAL_PAUSE', now)
            self.get_logger().warning(
                '[SEARCH] No AprilTag pose available; starting search'
            )

        phase, start_time = self.search
        elapsed = now - start_time

        if phase == 'INITIAL_PAUSE' and elapsed >= SEARCH_INITIAL_PAUSE:
            self.search = ('ROTATE', now)
            self.get_logger().info('[SEARCH] Rotating LEFT/CCW to find AprilTag')
        elif phase == 'ROTATE' and elapsed >= SEARCH_ROTATION_TIME:
            self.search = ('PAUSE', now)
            self.get_logger().info(
                '[SEARCH] Rotation finished; waiting for AprilTag'
            )
        elif phase == 'PAUSE' and elapsed >= SEARCH_PAUSE:
            self.search = ('ROTATE', now)
            self.get_logger().info('[SEARCH] Still no AprilTag; rotating again')

        if self.search[0] == 'ROTATE':
            self.command(0.0, TURN_SPEED)
        else:
            self.command(0.0, 0.0)


def main(args=None):
    rclpy.init(args=args)
    node = MovementController()

    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.command(0.0, 0.0)
        node.save_trajectory()
        node.destroy_node()

        if rclpy.ok():
            rclpy.shutdown()
        


if __name__ == '__main__':
    main()
