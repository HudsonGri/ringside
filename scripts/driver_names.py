"""which material each extra part gets and which rig carries it (shared by build and bake, no dependencies)"""
MAT = dict(Belt="web", Tether="tether", Tether_label="tether_label", Epaulette="epaulette", Flange="flange", Balaclava="balaclava", Skin="skin", Eye="eye", Earcup="plastic", Mic_boom="cable", Mic_foam="foam",
           Buckle_body="steel", Buckle_dial="plastic", Buckle_bar="alu", Tongue="steel", Slide="steel", Tail="web",
           Lead_thin="cable", Lead_mid="cable", Lead_relief="cable", Lead_plug="alu", Lead_coil="leadrubber", Tape="tape", Hair="hair", Hans_label="hans_label",
           Collar="flange", Collar_stitch="thread", Hood_hem="balaclava", Hood_stitch="thread", Cheekpad="cheek", Cheekpipe="cheekpipe", Lead_clip="plastic", Chinstrap="tether", Chinstrap_ring="steel",
           Hans_shell="hans_carbon", Hans_pad="hans_pad", Hans_grip="hans_grip", Hans_guide="hans_guide", Hans_bolts="steel")
RIGID = dict(Earcup="helmet", Cheek="helmet", Chinstrap="helmet", Mic="helmet", Hans_="hans", Tape="hans", Hair="helmet")   # parts that move with a rig instead of deforming


def longest(d, n):
    return next((d[k] for k in sorted(d, key=len, reverse=True) if n.startswith(k)), None)


def material(n):
    m = longest(MAT, n)
    if m is None:
        raise KeyError(n)
    return m


def rig(n):
    return longest(RIGID, n)
