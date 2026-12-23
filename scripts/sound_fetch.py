"""Fetch the source recordings for the cockpit mix. usage: sound_fetch.py OUTDIR [key ...]
Every entry: key -> (archive.org item, file, author/library, licence). Nothing here needs a login.
SONNISS = "Sonniss #GameAudioGDC bundle licence" (royalty-free, commercial use, no attribution required); text ships in each bundle as License.pdf."""
import sys, os, json, urllib.request, urllib.parse, hashlib, concurrent.futures as cf
G15, G16, G17, G18, G19, G20 = "SonnissGameAudioGDC", "SonnissGameAudioGDCPart2", "SonnissGameAudioGDCPart3", "SonnissGameAudioGDCPart4", "GameAudioGDCPart5", "SonnissGameAudioGDCPart6"
G23, G24 = "sonniss-gdc-2023-game-audio-bundle-normalized", "sonniss-gdc-2024-game-audio-bundle-normalized"
N15, N17, FREE = "sonniss-gdc-2015-game-audio-bundle-normalized", "sonniss-gdc-2017-game-audio-bundle-normalized", "alexander-kopeikin-moscow-ambience"      # the last one is "Sonniss free packs": same licence text, read 2026-12-22
S = "Sonniss #GameAudioGDC bundle licence (royalty-free)"; CC0 = "CC0 1.0"; SSE = "SSE_Library_VEHICLES"; P = "Pole Position Production"; B17 = "Sonniss.com - GDC 2017 - Game Audio Bundle/"
SRC = {
 # ego car: Lamborghini Aventador (L539 6.5 V12), on board, mic at the exhaust, with rpm ramps
 "avt_onboard": (G20, "Pole Position - Lamborghini Aventador 2014/lamborghini_aventador_t14_onbrd_start_drive_ramps_stop_off_exhaust_right_DPA4062.flac", P, S),
 # a real GT3 cockpit on the real Nordschleife: road, wind, trim, kerbs, compression
 "ring_gt3_int": (G20, "Pursuit Sound - Porsche 996 GT3 Nurburgring Lap/Porsche 996 GT3 Interior Mono.flac", "Pursuit Sound", S),
 # lead car
 "cup997_onboard": (G20, "Pole Position - Porsche 997 Cup 2012/Porsche, 997, Cup, t4, Onbrd, Start, Drive, Gearshifts, Stall, Drive, Stop, Off, Engine, Right, PZM.flac", P, S),
 # genuine overrun crackle, exhaust mics
 "viper_race_exh": (G23, "Pole Position Production - Dodge Viper GTS V10 Race Engine 2014/Dodge Viper GTS Race Engine - t4 - ONBRD - RAMPS - Drive Stop Off - EXHAUST - Left - DPA4062.flac", P, S),
 "amg_int": (G19, "Pole Position - Mercedes AMG GT R 2018/mercedes_amg_gtr_t13_onbrd_start_fast_drive_stop_off_interior_DPA4021.flac", P, S),
 "m570s_exh": (G20, "Pole Position - McLaren 570S 2016/McLaren_570S_t10_Onbrd_Fast_Various_Exhaust_Right_DPA4062.flac", P, S),
 # straight-cut race gearbox
 "z4gt3_intake": (G17, B17 + "Pole Position - BMW Z4 GT3 racecar/BMW_Z4_GT3_t1_onboard_startup_exit_pit_warmup_enter_pit_shutdown_intake.flac", P, S),
 # tyres on damp tarmac, water, stones
 "skid_wet": (G18, "Pole Position - Skids & Screeches Tarmac/Skids_Tarmac_t3_exterior_skidding_wet_tires_CSS5_handheld.flac", P, S),
 "wet_by": (G20, "Soundholder - Cars In Motion - Wet Asphalt/wet asphalt 28 medium speed passby long stereo D100.flac", "SoundHolder", S),
 "gravel_int": (G16, "3maze -  1960 Cadillac DeVille/cadillac_1960_int_drive_gravel_road_001_wide.flac", "3maze", S),
 "pebbles": (G23, "Pole Position Production - The Stone & Sand Library/Pebbles - DROP - Dense - Mono.flac", P, S),
 # trim, cage hardware
 "rattle_lock": (G17, B17 + "Antisample - Shakes and Rattles/LOCK_Metal_shake_rattle_short_medium.flac", "Antisample", S),
 "rattle_screws": (G17, B17 + "Antisample - Shakes and Rattles/SCREWS_Box_plastic_metal_shake_rattle_short_medium_long.flac", "Antisample", S),
 "rattle_runner": (G17, B17 + "Antisample - Shakes and Rattles/DRAWER_RUNNER_SLIDES_shake_short_medium_long.flac", "Antisample", S),
 # driver
 # a V12 heard from inside its own cabin on full pulls (three microphones), and a mid-mounted flat twelve from its engine bay
 "gtb_L": (G16, "Pole Position Production - Ferrari 275 GTB 1965/Ferrari_275_GTB_-65_t3_driving_ramps_various_accelerations_decelerations_interior_L.flac", P, S),
 "gtb_C": (G16, "Pole Position Production - Ferrari 275 GTB 1965/Ferrari_275_GTB_-65_t3_driving_ramps_various_accelerations_decelerations_interior_C.flac", P, S),
 "gtb_R": (G16, "Pole Position Production - Ferrari 275 GTB 1965/Ferrari_275_GTB_-65_t3_driving_ramps_various_accelerations_decelerations_interior_R.flac", P, S),
 "testarossa": (G23, "Pole Position Production - Ferrari Testarossa 1990/Ferrari, Testarossa, t6, Onbrd, Start, Drive, Steady RPMs, Engine, Mix.flac", P, S),
 # v3: grass and dirt, debris on the car, paddle, harness, gasp, open-window wind, cabin perspective
 "dirt_skids": (SSE, "SKID/VEHSkid_Car skids; dirt_CS_USC.flac", "Sunset Editorial / Craig Smith, USC", CC0),
 "dirt_skid2": (SSE, "SKID/VEHSkid_Car skid on dirt; no engine_CS_USC.flac", "Sunset Editorial / Craig Smith, USC", CC0),
 "grass_drag": (G20, "PMSFX - STEPS Dry Grass & Shrubs/PM_SDGS_213 Footstep Step Dry Grass Skid Drag.flac", "PMSFX", S),
 "grass_rustle": (G16, "Sonocaine - The Rustle/SON_The_Rustle_004 - Grass Rustling Heavy.flac", "Sonocaine", S),
 "mud_splat": (G18, "Soundrangers - Hydrology Bubbles and Splashes/mud_splat_heavy_03.flac", "Soundrangers", S),
 "stones_impact": (G16, "Mattia Cellotto - Rocks Momentum/Eradicated Tree - Stones Large Impacts Debris - 1 Meter. Debris,Stones,Soil,Impact,Rock,Impact,Fall,Various_04.flac", "Eradicated Tree", S),
 "body_dirt": (G19, "Red Libraries - Bodyfall/RL_bodyfall_Dirt_M4_Close_Stereo_Hard_Impact_10.flac", "Red Libraries", S),
 "hail_glass": (G23, "InspectorJ - Essentials 06 Rain/HAIL_InsJ_Hail_Interior_Glass_02_LOOP.flac", "InspectorJ", S),
 "splat_tomato": (G17, "Sonniss.com - GDC 2017 - Game Audio Bundle/Nikkö Barrera-Amaya - Vegetable Madness/SQUEEZE_Tomato_8.flac", "Nikko Barrera-Amaya", S),
 "splat_orange": (G18, "Ancora Audio - VEGECIDE!/Squishes_Orange_3.flac", "Ancora Audio", S),
 "splat_soft": (G15, "Timothy McHugh - Gorification [HD]/gore - wood beating flesh wet blood splat - soft - 14.wav", "Timothy McHugh", S),
 "paddle_rs4": (G23, "Pole Position Production - Audi RS 4 2013/Audi RS4 - t14 - VAR SFX - Gear Shift Paddle - MS Decoded - RSM191.flac", "Pole Position Production", S),
 "lever_wrc": (G24, "Pole Position - Ford Fiesta WRC2 2022/Ford Fiesta WRC2 - t10 - VAR SFX - Gear Stick Movement - MS Decoded - RSM191.flac", "Pole Position Production", S),
 "belt_s2000": (G23, "Pole Position Production - Honda S2000 2002/Honda S2000 - t13 - VAR SFX - Seat Belt Strap and Latch Movement - MS Decoded - RSM191.flac", "Pole Position Production", S),
 "creak_leather": (G15, "RDGSFX005 - Squeaks and Creaks_v2/SQUEAKS AND CREAKS Leather Jacket Creaks 05.M.wav", "RDGSFX / Russell Gorsky", S),
 "creak_biker": (G18, "Effectsworks – CREAKS, SQUEAKS & SQUEALS/Leather_Scrunch_Jacket_Biker_File_3_Takes_7.flac", "Effectsworks", S),
 "gear_army": (G17, "Sonniss.com - GDC 2017 - Game Audio Bundle/Joshua Reinhardt - Ultimate Cloth and Prop Collection/PR ARMY GEAR ROOM_WALK_C414.flac", "Joshua Reinhardt", S),
 "cloth_shake": (G16, "3maze -  The Closet/shake_clothing_001.flac", "3maze", S),
 "gasp_owen": (G24, "UberDuo - Inhale – Owen – Character Playset/HMNBrth_Human, Adult, Male, Breath, Surprise, Gasp_UberDuo_INHL_17.flac", "UberDuo", S),
 "breath_mask": (G18, "Gamemaster Audio - Punch and Combat Sounds/voice_male_breathing_mask_loop_run_02.flac", "Gamemaster Audio", S),
 "breath_grunt": (G23, "Pole Position Production - The Grunts Library/Male 1 - Breathing - Gasping - Ehrlund M1.flac", "Pole Position Production", S),
 "freeway_open": (G19, "2496SoundEffects - Surround In the City 5.1/Auto Interior On Busy Freeway Driving Fast Windows Open, Car Bys Fast -5.1 LCRLsRsLf.flac", "2496SoundEffects", S),
 "car_scrape": (G15, "Coll Anderson - Car Destruction/EFX EXT Car Impacts and Scrapes 19 A.wav", "Coll Anderson", S),
 "car_drop": (G17, "Sonniss.com - GDC 2017 - Game Audio Bundle/Pole Position - Car Debris, Impacts & Crashes/mercedes_benz_dropped_1m_on_concrete_ls-5_2.flac", "Pole Position Production", S),
 "bumps_int": (G20, "Ivo Vicic - Honda Accord Type S/21 Driving situation 03_speed bumps on road_Interior_suburbs_stereo_position 03.flac", "Ivo Vicic", S),
 "exige_int": (G20, "Pole Position - Lotus Exige-S 2013/lotus_exige_t9_onbrd_drive_gearshifts_mix_interior.flac", "Pole Position Production", S),
 # dirt barrage: debris on a hard roof, crushed rock, grit, a car bonnet
 "grit_throw": (G16, "Eiravaein Sound - Grit/Grit,course,hardsurface,throw,scatter.flac", "Eiravaein Sound", S),
 "grit_drop": (G16, "Eiravaein Sound - Grit/Grit,course,hardsurface,dropping,scatter,alt1.flac", "Eiravaein Sound", S),
 "crushed_st": (G23, "Pole Position Production - The Stone & Sand Library/Small Crushed Rock - DROP - Thick - Stereo.flac", "Pole Position Production", S),
 "tile_debris": (G23, "Justsoundeffects - Stones and Debris/CERMCrsh_Debris Falling On Ceramic Roof Tile With Metal Trash_JSE_SD.flac", "Justsoundeffects", S),
 "hood_land": (G20, "Pole Position - Toyota Land Cruiser LX Turbo 1985/Toyota_Land_Cruiser_t14_Var_SFX_Hood_Various_Engine_Center_MKH8020.flac", "Pole Position Production", S),
 "crushed_mono": (G23, "Pole Position Production - The Stone & Sand Library/Crushed Rock - DROP - Thick - Mono.flac", "Pole Position Production", S),
 # v5: wet road (cars passing on wet asphalt, a car through puddles, water jets, splashes, drops on a car window from inside), dirt on the windscreen
 "wet_ren14": (G20, "Soundholder - Renault Master IV 2.3 DCI 165/renault master 2.3 dci wet asphalt ext 14 pass slow long whoosh.flac", "SoundHolder", S),
 "wet_ren12": (G20, "Soundholder - Renault Master 2.3 dci/renault master 2.3 dci wet asphalt ext 12 pass medium speed.flac", "SoundHolder", S),
 "wet_slush11": (G20, "Soundholder - Cars In Motion - Wet Asphalt/slush asphalt 11 medium speed puddles stereo D100.flac", "SoundHolder", S),
 "water_squirts": (G17, B17 + "Articulated Sounds - 100 Fountains/FOUNTAIN Small, Splashes of Multiple Squirts on the Ground, Close.flac", "Articulated Sounds", S),
 "water_blow": (G20, "Bluezone - Splash/Bluezone_BC0256_water_splash_small_008.flac", "Bluezone", S),
 "water_sheet": (G20, "Bluezone - Splash/Bluezone_BC0256_water_splash_008.flac", "Bluezone", S),
 "drops_window": (G19, "Sound Ex Machina - RAIN CITY/Heavy rain drops on a car window, steady, recorded indoors, loop.flac", "Sound Ex Machina", S),
 "soil_debris": (G16, "Alexander Kopeikin - Rocks/soil and dirt debris heavy 13.flac", "Alexander Kopeikin", S),
 "rock_dirt": (G17, B17 + "Mechanical Wave - Rock,Brick and Dirt - Part 02/Multiple Rock Hit Dirt_RBDII 07.flac", "Mechanical Wave", S),
 "pebble_roll": (G20, "Tatak Audio - Rocks and Debris/Tatak_ROCKS_Pebbles Dust Tumbling Rolling Debris.flac", "Tatak Audio", S),
 # ---- the behind-the-scenes reel (sound_reel.py) ----
 # places and air
 "ir_forest": (G18, "Pole Position - The Outdoor Gun Acoustics Library/MP5_forest_road_10m_behind_gun_pointing_at_forest_off_axis_MKH8060.flac", "Pole Position", S),
 "ir_valley": (G18, "Pole Position - The Outdoor Gun Acoustics Library/AK5_valley_field_forest_50m_behind_gun_off_axis_behind_buildings_M10.flac", "Pole Position", S),
 "ir_open": (G18, "Pole Position - The Outdoor Gun Acoustics Library/AK47_big_open_area_2m_above_behind_gun_RSM191_M.flac", "Pole Position", S),
 "bunker": (G17, B17 + "SoundHolder -  Bunkers/ambient bunker water dripping wind stereo ORTF 8040.flac", "SoundHolder", S),
 "treeline": (G17, B17 + "Hzandbits - Wind In Trees/Wind,Ext,Breeze,Treeline,Whoosh,Noise,Constant.flac", "Hzandbits", S),
 "dew": (G16, "Mindful Audio - Woodland Atmosphere/MAFX001 dew drops wind birds woodpecker.flac", "Mindful Audio", S),
 "thunder": (N15, "Soundopolis - Natures Fury_Thunder/Thunder_Rumble_Deep_Fienup_003.flac", "Soundopolis", S),
 "cavedrip": (G18, "Soundrangers - Hydrology Bubbles and Splashes/cave_drips_05_30_loop.flac", "Soundrangers", S),
 # grains of light, glass, clay
 "beads": (FREE, "Eiravaein Works - Helina/Helinä,windchimes,Pacific,obsidian,beads,kelppods,noclapper,nowindcatcher,twine,release,gentle,shorttail,MidSide.flac", "Eiravaein Works", S),
 "shards": (G17, B17 + "Double Trouble Audio - Shards/SHARDS [LD Mono] 24 - Trickle, Glass, Metal, Debree.flac", "Double Trouble Audio", S),
 "thinice": (G17, B17 + "Mindful Audio - Elements - Ice/thin ice cracks crunchy 06.flac", "Mindful Audio", S),
 "sugar": (G17, B17 + "Alexander Ahura -  Groats Part1/Sugar Into Cardboard Cup-012.flac", "Alexander Ahura", S),
 "glass_tone": (N17, "Raconteur Sound - Crystal Glasses- Tones and Drones\t/Crystal, Glass, Huge, Tone, Rubbing, Musical_04.flac", "Raconteur Sound", S),
 "glass_tone2": (G17, B17 + "Raconteur Sound - Crystal Glasses- Tones and Drones_/Crystal, Glass, Tall Narrow, Tone, Rubbing, Musical_05.flac", "Raconteur Sound", S),
 "stonetrickle": (G23, "Justsoundeffects - Stones and Debris/DIRTCrsh_Stone Sand Trickle Reverberant 01_JSE_SD.flac", "Justsoundeffects", S),
 "bucket": (G23, "Mechanical Wave - Excavator Sounds/VEHCnst_Bucket Pour Earth_MWSFX_EXS 07.flac", "Mechanical Wave", S),
 # big metal
 "tank": (G19, "BlueZone - Heavy Metal Impact Sound Effects/Bluezone_BC0251_heavy_metal_impact_large_tank_01_03.flac", "BlueZone", S),
 "airdrum": (G17, B17 + "Double Trouble Audio - Metal Resonances/MR - Large Metal Air Drum C, Dark Resonance, Creaking, Metal [192 kHz].flac", "Double Trouble Audio", S),
 "blacksmith": (G17, B17 + "SoundBits - The Blacksmith/Metal_Plate_Hit_02_06.flac", "SoundBits", S),
 "boxlid": (G17, B17 + "SoundHolder -  Metal Contact/contact small metal box lid subtle hits with finger resonate mono.flac", "SoundHolder", S),
 # small mechanics, helmet, cockpit
 "ratchet": (G23, "344 Audio - Nuts And Bolts/Ratchet Clicking, Spin Once To Slow, Spin Twice To Slow, Spin Intermittent.flac", "344 Audio", S),
 "carabiner": (FREE, "344 Audio - Climbing Gear Foley Vol. 1/EQUISprt_Climbing Gear, Carabiner, Screwing Lock 01_344 Audio_Climbing Gear Foley Vol 1.flac", "344 Audio", S),
 "latch_alu": (G17, B17 + "Eiravaein Sound - Latchlocker/Latchlocker,aluminum,link,jostle,slide,click,out,over.flac", "Eiravaein Sound", S),
 "latch_steel": (G17, B17 + "Eiravaein Sound - Latchlocker/Latchlocker,steel,lever,small,close,release,squeak,snap,ring.flac", "Eiravaein Sound", S),
 "latch_p4": (G19, "Pole Position - Peugeot P4/peugeot_p4_t26_var_sfx_latch_MKH8040.flac", "Pole Position", S),
 "briefcase": (G18, "Airborne Sound - Office/Briefcase,Latch,Open,Release,Close,Squeaky,Series.flac", "Airborne Sound", S),
 "buckle": (G20, "Wav Junction Sound Effects - Zippers, Buckles & Clothing/0003_Buckle_Snap_and_Unsnap_2.flac", "Wav Junction Sound Effects", S),
 "helmet_on": (FREE, "SoundBits - Motorcycles - Honda/MOVEMisc_Honda CB750 Hornet Get On Bike Helmet On 02_SNDBTS_MCH.flac", "SoundBits", S),
 "thunk": (FREE, "Epic Stock Media - HD Lock And Mechanism Sound Design Kit/MECHLtch_Click Deep Mechanism Latch Button Nearfield Thunk 02_ESM_HDLM.flac", "Epic Stock Media", S),
 "aerosol": (G16, "Kevin Durr - Essential Bathroom Sounds/hairspray 2.flac", "Kevin Durr", S),
 "suede": (G16, "3maze -  Scratch - Multi-Surface Fingernail Scratches/nails_on_velvet_single_002.flac", "3maze", S),
 "glove_creak": (G17, B17 + "SoundBits - Unsettling Creaks and Squeaks – Extension I/UCnS_LeatherGlove_01_Creaks_13.flac", "SoundBits", S),
 "nail_tile": (G16, "3maze -  Scratch - Multi-Surface Fingernail Scratches/nails_on_ceramic_tile_single_001.flac", "3maze", S),
 "cam_lenscap": (G20, "PMSFX - Point and Shoot FUJI Cam/PM_POS_FUJI_MKH8040_6 Camera, lesen cap on off, click.flac", "PMSFX", S),
 "cam_aperture": (G20, "PMSFX - Point and Shoot FUJI Cam/PM_POS_FUJI_MKH8060_27 Camera, aperure ring, click, movement, open, close.flac", "PMSFX", S),
 "zivko": (G20, "Pole Position - Zivko Edge 540/Zivko, Edge, 540, t24, Var SFX, Button, 1, MS, RSM191.flac", "Pole Position", S),
 "miata_glove": (G20, "Soundholder - Mazda Miata MX5 NBFL 1.6 Stock/Mazda Miata MX5 NBFL 1.6 Stock - Foley - 22 - INT - gloves compartment.flac", "Soundholder", S),
 "relay_bmw": (G20, "Soundholder - Car Foley/bmw 530d e60 foley turn signal mono.flac", "Soundholder", S),
 "relay_loud": (G18, "Omar Alvarado - Household, kitchen and hotel sounds/Electric power surge protector turned on with beep and loud relay clicks, pause, relay click with buzz2.flac", "Omar Alvarado", S),
 "fuelpump": (G23, "Pole Position Production - Cessna 172 Skyhawk 1979)/Cessna 172 - t11 - VAR SFX - Fuel Pump - ORTF - MKH8040.flac", "Pole Position Production", S),
 # earth and mud
 "dig002": (G23, "TheWorkRoom Audio Post - Digging/DIG002.flac", "TheWorkRoom Audio Post", S),
 "carpet": (N15, "RDGSFX007 - Rips and Tears v.2/RIPS AND TEARS Carpet Tear 02.flac", "RDGSFX007", S),
 "mudloop": (G23, "RYK-Sounds - Footstep/mud 1 loop.flac", "RYK-Sounds", S),
 "mudstep": (G20, "Bluezone - Mountain Dweller - Orc Sound Effects/Bluezone_BC0261_mountain_dweller_creature_orc_footstep_mud_texture_003.flac", "Bluezone", S),
 "mudtex": (G20, "Bluezone - Cave Creature Sound Effects/Bluezone_BC0272_creature_texture_mud_006.flac", "Bluezone", S),
 "slide21": (N15, "Coll Anderson - Sliding Whoosh By/EFX SD Sliding Whoosh By 21.flac", "Coll Anderson", S),
 "rodwhoosh": (G16, "SoundBits -  Just Whoosh 3 | Whoosh Essentials/Whoosh_Rod_Pole_022.flac", "SoundBits", S),
}
STUDY = {"gtb_L", "gtb_C", "gtb_R", "exige_int"}      # measured as references for the cabin sound, not in the mix and not needed to render it
def get(key, out):
    item, name, author, lic = SRC[key]; ext = os.path.splitext(name)[1]; f = os.path.join(out, key + ext)
    if not os.path.exists(f):
        u = "https://archive.org/download/" + item + "/" + urllib.parse.quote(name)
        for t in range(4):
            try:
                with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "ring-film-research/1.0"}), timeout=300) as r, open(f + ".part", "wb") as o:
                    while (b := r.read(1 << 20)): o.write(b)
                os.rename(f + ".part", f); break
            except Exception as e: err = e
        else: return f"{key} FAILED {err!r}"
    if ext == ".flac":      # a few files are 32-bit FLAC, which libsndfile cannot read
        import soundfile, subprocess
        try: soundfile.read(f, frames=1000)
        except Exception: w = f[:-5] + ".wav"; os.path.exists(w) or subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", f, "-c:a", "pcm_s24le", w], check=True); f = w
    return f"{key} {os.path.getsize(f)/1e6:.1f} MB"
if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); keys = sys.argv[2:] or [k for k in SRC if k not in STUDY]
    with cf.ThreadPoolExecutor(3) as ex:
        for r in ex.map(lambda k: get(k, out), keys): print(r, flush=True)
    json.dump({k: dict(item=v[0], file=v[1], author=v[2], licence=v[3], url="https://archive.org/details/" + v[0]) for k, v in SRC.items()}, open(os.path.join(out, "sources.json"), "w"), indent=1)
