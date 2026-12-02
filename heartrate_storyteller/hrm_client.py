# sudo rfcomm watch hci0
import serial
import tkinter as tk
from tkinter import ttk

root = tk.Tk()
root.title("Heart Rate Storyteller")
root.geometry("640x480")
frm = ttk.Frame(root, padding=20)
frm.grid()

# Create the application variable and give it an initial value.
bpm = tk.DoubleVar(value=-1.0)
spo2 = tk.DoubleVar(value=-0.0)
rmssd = tk.DoubleVar(value=69.0)
messages = ("You aren't trying very hard! Here's a motivational story to get you to work harder: \n\n",
            "Good work. Keep it up. Here's a story to enjoy while you run: \n\n",
            "Your heart rate is getting a little too high. Here's a calming mantra to help you relax:\n\n")
story = "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor incididunt ut labore et dolore magna aliqua."

# Tell the entry widget to track the variable.
bpm_entry = tk.Entry(frm, textvariable=bpm)
spo2_entry = tk.Entry(frm, textvariable=spo2)
rmssd_entry = tk.Entry(frm, textvariable=rmssd)

story_entry = tk.Text(frm, width=60, height=20)
story_entry.insert(tk.END, story)

l_bpm = tk.Label(frm, text="BPM:")
l_bpm.grid(column=0, row=0)
bpm_entry.grid(column=0, row=1)
l_spo2 = tk.Label(frm, text="SPO2:")
l_spo2.grid(column=1, row=0)
spo2_entry.grid(column=1, row=1)
l_rmssd = tk.Label(frm, text="RMSSD:")
l_rmssd.grid(column=2, row=0)
rmssd_entry.grid(column=2, row=1)
l_story = tk.Label(frm, text="Helpful Story:")
l_story.grid(columnspan=3, row=2)
story_entry.grid(columnspan=3, row=3)

serial_port = serial.Serial("/dev/rfcomm0")
thresholds = (90, 130)

def readFromSerial():
    while(1):
        data = serial_port.readline().decode("utf-8").split()
        bpm.set(round(float(data[0])))
        spo2.set(float(data[1]))
        rmssd.set(float(data[2]))
        if bpm < thresholds[0]:
            story_entry.delete(1.0, tk.END)
            story_entry.insert(tk.END, messages[0] + story)
            bpm_entry.configure(background="#FFFFAA")
        elif bpm < thresholds[1]:
            story_entry.delete(1.0, tk.END)
            story_entry.insert(tk.END, messages[1] + story)
            bpm_entry.configure(background="#66FF88")
        else:
            story_entry.delete(1.0, tk.END)
            story_entry.insert(tk.END, messages[2] + story)
            bpm_entry.configure(background="#FF9966")

readFromSerial()
