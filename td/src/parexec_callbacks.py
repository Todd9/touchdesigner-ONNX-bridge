# Parameter Execute DAT watching the ONNX Bridge component's custom parameters.

def onValueChange(par, prev):
	op('bridge_logic').module.push_par(parent(), par)
	return

def onPulse(par):
	op('bridge_logic').module.on_pulse(parent(), par)
	return
