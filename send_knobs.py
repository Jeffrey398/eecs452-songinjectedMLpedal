
"""
send_knobs.py

Send predicted Drive, Tone and Level settings to the
Daisy Seed3 over USB serial and wait for acknowledgment.
"""

import argparse
import time
import math
import serial

BAUD_RATE = 115200


def build_line(drive, tone, level):
    """Validate and format pedal settings."""

    values = [float(drive), float(tone), float(level)]

    if not all(math.isfinite(v) and 0 <= v <= 1
               for v in values):
        raise ValueError("Knob values must be between 0 and 1")

    return f"{values[0]:.4f},{values[1]:.4f},{values[2]:.4f}\n"


def send(port, line, timeout=5.0):
    """Send a command and wait for the Seed3 response."""

    with serial.Serial(port, BAUD_RATE, timeout=0.2) as ser:

        # Allow the USB connection to settle
        time.sleep(1)
        ser.reset_input_buffer()

        # Send the command
        ser.write(line.encode("ascii"))
        ser.flush()

        deadline = time.monotonic() + timeout
        reply = None

        while time.monotonic() < deadline:

            response = ser.readline().decode(
                "ascii", errors="replace"
            ).strip()

            if not response:
                continue

            print("Seed3:", response)

            if response == "OK":
                reply = response

            elif response.startswith("ERR"):
                return response

            # Final line of the firmware's WH parameter output
            elif response.startswith("Output gain:") and reply:
                return reply

        if reply:
            return reply

        return "ERR: No acknowledgment received"


def main():
    parser = argparse.ArgumentParser(
        description="Manually control the Seed3 pedal"
    )

    parser.add_argument("--port", required=True)
    parser.add_argument("--drive", type=float, default=0.5)
    parser.add_argument("--tone", type=float, default=0.5)
    parser.add_argument("--level", type=float, default=0.5)

    args = parser.parse_args()

    line = build_line(args.drive, args.tone, args.level)

    print("Sending:", line.strip())

    reply = send(args.port, line)

    print("Reply:", reply)

    return 0 if reply == "OK" else 1


if __name__ == "__main__":
    raise SystemExit(main())
