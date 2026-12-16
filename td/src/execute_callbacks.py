# Execute DAT: auto-start, watchdog/reconnect, and clean shutdown.

def onStart():
	op('bridge_logic').module.on_start(parent())
	return

def onFrameStart(frame):
	op('bridge_logic').module.tick(parent())
	return

def onExit():
	op('bridge_logic').module.on_exit(parent())
	return
