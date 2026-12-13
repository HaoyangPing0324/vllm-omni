import pathlib, subprocess, numpy as np, json
for w,h in [(512,320),(832,480)]:
    paths = [pathlib.Path(f"{a}-{w}x{h}.bf16") for a in ("base","src")]
    assert paths[0].read_bytes()==paths[1].read_bytes()
    for p in paths:
        m=p.with_suffix(".mp4")
        values=(np.fromfile(p,dtype='<u2').astype('<u4')<<16).view('<f4').reshape(3,9,h,w)
        assert np.isfinite(values).all()
        rgb=np.rint(np.clip((values.transpose(1,2,3,0)+1)*127.5,0,255)).astype('uint8')
        subprocess.run(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s',f'{w}x{h}','-r','9','-i','-','-an','-c:v','libx264','-threads','3','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(m)],input=rgb.tobytes(),check=True)
        info=json.loads(subprocess.check_output(['ffprobe','-v','error','-count_frames','-select_streams','v:0','-show_entries','stream=duration,width,height,nb_read_frames,avg_frame_rate,codec_name','-of','json',str(m)]))['streams'][0]
        assert int(info['nb_read_frames'])==9 and info['avg_frame_rate']=='9/1' and float(info['duration'])==1
        print(m,info)
    assert paths[0].with_suffix('.mp4').read_bytes()==paths[1].with_suffix('.mp4').read_bytes()
