# sudo rfcomm connect hci0 2C:CF:67:50:F0:53
import serial
import asyncio
import threading
from max30102.heartrate_monitor import HeartRateMonitor

serial_port = serial.Serial("/dev/rfcomm0")

hrm_data_event = asyncio.Event()

hrm = HeartRateMonitor(hrm_data_event)
hrm.start_sensor()

# AR: thread for sending to Serial whenever we get new data from the sensor
def updateCharacteristic():
    while True:
        hrm_data_event.wait()
        barr = bytearray(f"{hrm.bpm} {hrm.spo2} {hrm.rmssd}\n", "utf-8")
        serial_port.write(barr)

# start monitoring data from the heart rate sensor
hrm_data_thread = threading.Thread(target=updateCharacteristic)
hrm_data_thread.start()
