"""Self-contained FPA example, G01 WFI01 source #71360. No ASDF files needed."""

from pathlib import Path

import numpy as np

from roman_trace import Registration, TraceModel

model = TraceModel(Registration.read(Path(__file__).with_name("G01.json")))
u, v = -0.027908493268371477, 0.10433509469293888
beam = model.get_beam_trace(xref_fpa=u, yref_fpa=v, sca=1, order="1", width=1)[0]
x, y = beam["trace_sca_x"][0], beam["trace_sca_y"][0]
on = (x >= 0) & (x < 4088) & (y >= 0) & (y < 4088)
print("In-frame samples [µm, x, y]")
print(np.column_stack((beam["trace_wvl"][0], x, y))[on])
print("x and wavelength at rows 3811, 3900")
print(model.at_rows(u, v, 1, [3811, 3900]))
