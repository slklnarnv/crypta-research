"""End-to-end validation on the authentic U-264 message (broken by Stefan
Krah's M4 project in 2006; settings and text published on
ciphermachinesandcryptology.com). Real 1942 Kriegsmarine traffic."""

import numpy as np

from crypta.enigma.m4 import M4Key, M4Machine
from crypta.enigma.m4_kernels import decrypt_direct_m4, scrambler_table_m4
from crypta.enigma.wiring import to_ints, to_text

CT = (
    "NCZW VUSX PNYM INHZ XMQX SFWX WLKJ AHSH NMCO CCAK UQPM KCSM HKSE INJU "
    "SBLK IOSX CKUB HMLL XCSJ USRR DVKO HULX WCCB GVLI YXEO AHXR HKKF VDRE "
    "WEZL XOBA FGYU JQUK GRTV UKAM EURB VEKS UHHV OYHA BCJW MAKL FKLM YFVN "
    "RIZR VVRT"
)
PT_HEAD = "VONVONJLOOKSJHFFTTTEINSEINSDREIZWOYYQNNSNEUNINHALTXXBEIANGRIFF"


def test_u264_authentic_message():
    key = M4Key(
        greek=0,  # Beta
        rotors=(1, 3, 0),  # slow II, middle IV, fast I
        rings=(0, 0, 0, 21),  # A A A V
        positions=(21, 9, 13, 0),  # V J N A
        reflector=0,  # B-Thin
        plugs=[(ord(a) - 65, ord(b) - 65) for a, b in
               ("AT BL DF GJ HM NW OP QY RZ VX".split())],
    )
    ct = to_ints(CT)
    pt = M4Machine(key).decrypt(to_text(ct))
    assert pt.startswith(PT_HEAD), pt[:60]
    # kernel agrees with the readable machine
    out = np.empty_like(ct)
    decrypt_direct_m4(key.to_array(), ct, out)
    np.testing.assert_array_equal(out, to_ints(pt))
