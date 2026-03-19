#!/usr/bin/env python3
"""
UAV-MemTune entrypoint.
Modes:
1. Standard: process user instruction (default)
2. Dream: offline rehearsal
"""

import argparse
import logging
import os
import sys
import time

try:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.config import Config
from core.uav_system import UAVMemTuneSystem
from agents.offline_rehearsal_agent import OfflineRehearsalAgent

LOG_DIR = "logs"
MEMORY_DIR = os.path.join("data", "memory")

os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler(os.path.join(LOG_DIR, "uav_system.log"), mode="a", encoding="utf-8"),
    ],
)
logger = logging.getLogger(__name__)


def run_dream_mode() -> bool:
    logger.info("[Mode] Dream (Offline Rehearsal)")

    config = Config()
    agent = OfflineRehearsalAgent(config)

    target_img = "./output/exploration/explored_map_final.jpg"
    if not os.path.exists(target_img):
        logger.info("No exploration map found, using default image.")
        target_img = "./data/images/67.jpg"

    if not os.path.exists(target_img):
        logger.error(f"Image not found: {target_img}")
        return False

    print(f"Rehearsal image: {target_img}")
    start_time = time.time()
    stats = agent.rehearse_and_memorize(target_img)
    duration = time.time() - start_time

    print(f"\nRehearsal report ({duration:.2f}s):")
    print(f"  - scanned: {stats['scanned']}")
    print(f"  - dreamed: {stats['dreamed']}")
    print(f"  - memorized: {stats['memorized']}")

    return stats["memorized"] > 0


def run_standard_mode(instruction: str) -> bool:
    logger.info("[Mode] Standard Instruction")

    if not instruction:
        logger.error("Instruction is required.")
        return False

    uav_system = UAVMemTuneSystem()
    explored_map = "./output/exploration/explored_map_final.jpg"
    if os.path.exists(explored_map):
        uav_system.current_map_source = explored_map
        logger.info(f"Loaded exploration map: {explored_map}")

    result = uav_system.process_mission_request(instruction)

    print("\n" + "=" * 80)
    if result["success"]:
        print("Mission succeeded.")
        print(f"Method: {result.get('processing_method', 'unknown')}")
        print(f"Execution time: {result.get('execution_time', 0):.2f}s")
        reused = result.get("subtasks_reused", 0)
        total = result.get("subtasks_total", 0)
        if total > 0:
            print(f"Reuse: {reused}/{total} ({reused/total:.1%})")
        plan = result.get("flight_plan", [])
        print(f"Flight plan commands: {len(plan)}")
        if plan:
            print(f"  first: {plan[0]}")
            print(f"  last: {plan[-1]}")
        print("Output files: output/missions/")
    else:
        print(f"Mission failed: {result.get('error')}")
    print("=" * 80 + "\n")

    return result["success"]


def main() -> bool:
    parser = argparse.ArgumentParser(description="UAV-MemTune Control System")

    if len(sys.argv) > 1 and sys.argv[1] == "dream":
        subparsers = parser.add_subparsers(dest="mode", help="Modes")
        subparsers.add_parser("dream", help="Offline rehearsal")
        parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    else:
        parser.add_argument("instruction", nargs="?", type=str, help="Mission instruction")
        parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")

    args = parser.parse_args()

    os.makedirs(LOG_DIR, exist_ok=True)
    os.makedirs(MEMORY_DIR, exist_ok=True)

    if hasattr(args, "mode") and args.mode == "dream":
        success = run_dream_mode()
    else:
        if not args.instruction:
            parser.print_help()
            print("\nError: instruction required, or use dream mode.")
            return False
        success = run_standard_mode(args.instruction)

    return success


if __name__ == "__main__":
    ok = main()
    sys.exit(0 if ok else 1)


UAVSystem = UAVMemTuneSystem
