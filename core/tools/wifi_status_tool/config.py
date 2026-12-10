import os

WLC_HOST: str  = os.getenv("CISCO_WLC_HOST", "172.21.63.10")
WLC_COMMUNITY: str = os.getenv("CISCO_WLC_COMMUNITY", "CenterInform")