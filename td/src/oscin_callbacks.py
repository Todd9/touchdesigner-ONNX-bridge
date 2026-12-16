# Callbacks for the OSC In DAT: forward every message to bridge_logic.

def onReceiveOSC(dat, rowIndex, message, byteData, timeStamp, address, args, peer):
	op('bridge_logic').module.on_osc(parent(), address, args)
	return
