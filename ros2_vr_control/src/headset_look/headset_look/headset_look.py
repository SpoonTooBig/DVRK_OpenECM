import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped
from sensor_msgs.msg import JointState
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from scipy.spatial.transform import Rotation as R
from sensor_msgs.msg import JointState
import numpy as np
import termios
import threading
import sys 
import select
import tty 

class HeadsetLook(Node):
    def __init__(self):
        super().__init__('headset_look')
        
        # self.p_prev = [0, 0, 0]
        self.q_prev = R.from_quat([0, 0, 0, 1])
        
        # When clutch is true the headset will not move the headset
        self.clutch = False
        
        # Variable to scale speed based on zoom
        self.k = 1
        
        self.settings = termios.tcgetattr(sys.stdin)
        self.key_thread = threading.Thread(target=self._keyboard_loop, daemon=True)
        self.key_thread.start()
        
        qos_profile = QoSProfile(
            depth=10,
            reliability=ReliabilityPolicy.RELIABLE,
            history=HistoryPolicy.KEEP_LAST
        )
        
        self.headset_pose_sub = self.create_subscription(
            PoseStamped,
            '/headset_pose',
            self.pose_callback,
            qos_profile
        )
        
        self.ecm_js_sub = self.create_subscription(
            JointState,
            '/ECM/measured_js',
            self.zoom_callback,
            qos_profile
        )
        self.move_publisher = self.create_publisher(JointState, '/ECM/move_jr', qos_profile)

    def pose_callback(self, msg):        
        p = [msg.pose.position.x, msg.pose.position.y, msg.pose.position.z] 
        q = R.from_quat([msg.pose.orientation.x, msg.pose.orientation.y, msg.pose.orientation.z, msg.pose.orientation.w])
        
        r_delta = q * self.q_prev.inv()
        rpy_diff = r_delta.as_euler('xyz', degrees=False)        
        self.q_prev = q
        
        # if clutch is engaged do nothing
        if self.clutch:
            return
        
        new_js = JointState()
        
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = ''

        #print(f"rpy_diff: [{', '.join(f'{(v + 0.0):7.3f}' for v in rpy_diff)}]")
        new_js.position = [-rpy_diff[1]*self.k, rpy_diff[0]*self.k, 0, 0]
        
        self.move_publisher.publish(new_js)
        
    def zoom_callback(self, msg):
        measured_zoom = msg.position[2]
        self.k = np.clip(measured_zoom/.240, 0.5, 1.0) # Reduce speed when zoomed out further, clip at a non zero minimum value
        
    def _keyboard_loop(self):
        try:
            while rclpy.ok():
                tty.setraw(sys.stdin.fileno())
                rlist, _, _ = select.select([sys.stdin], [], [], 0.1)
                if rlist:
                    key = sys.stdin.read(1)
                    if key == ' ':
                        self.clutch = not self.clutch
                        # Restore terminal briefly so logger prints cleanly
                        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
                        self.get_logger().info(f'Clutch toggled to: {self.clutch}')
                    elif key == '\x03':  # CTRL-C
                        rclpy.shutdown()
                        break
        finally:
            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self.settings)
        
        
def main(args=None):
    rclpy.init(args=args)
    headsetlook = HeadsetLook()

    try:
        rclpy.spin(headsetlook)
    except KeyboardInterrupt:
        pass
    finally:
        termios.tcsetattr(sys.stdin, termios.TCSADRAIN, headsetlook.settings)
        headsetlook.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
  main()