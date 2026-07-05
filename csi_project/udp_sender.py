"""
CSI高速发包工具
================
用途：替代ping，以100ms间隔向ESP32发UDP包，将CSI帧率提升到~10fps
用法：python udp_sender.py
      python udp_sender.py --ip 192.168.43.12  （指定IP）
      python udp_sender.py --interval 50        （50ms间隔，约20fps）
"""

import socket
import time
import argparse

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--ip',       default='192.168.43.12', help='ESP32的IP地址')
    parser.add_argument('--port',     type=int, default=5678,  help='目标端口')
    parser.add_argument('--interval', type=int, default=100,   help='发包间隔(ms)')
    args = parser.parse_args()

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_BROADCAST, 1)

    target = (args.ip, args.port)
    payload = b"CSI_PROBE"
    interval_s = args.interval / 1000.0

    print(f"[发包] 目标: {args.ip}:{args.port}")
    print(f"[发包] 间隔: {args.interval}ms → 理论帧率: {1000//args.interval}fps")
    print(f"[发包] 开始发包，Ctrl+C 停止\n")

    count = 0
    start = time.time()
    try:
        while True:
            sock.sendto(payload, target)
            count += 1
            if count % 50 == 0:
                elapsed = time.time() - start
                print(f"  已发 {count} 包，运行 {elapsed:.0f}s，实际速率 {count/elapsed:.1f} pps")
            time.sleep(interval_s)
    except KeyboardInterrupt:
        print(f"\n[停止] 共发送 {count} 个包")
    finally:
        sock.close()

if __name__ == "__main__":
    main()
