
# whole adjusters: the frame lies clear of the webbing, the strap passes over the middle bar as a loop
import bpy, numpy as np, os
def rd(p):
    nv,_,_,ns=np.fromfile(p,'<i4',4,offset=16); return np.fromfile(p,'<f4',offset=32).reshape(ns,nv,3).astype(float)
def wr(p,X):
    with open(p,'wb') as f: f.write(b'POINTCACHE2\0'+np.array([1,X.shape[1]],'<i4').tobytes()+np.array([1,1],'<f4').tobytes()+np.array([X.shape[0]],'<i4').tobytes()+X.astype('<f4').tobytes())
CD=R+'/out/driver_cache/v21/'; os.makedirs(CD,exist_ok=True)
for s in 'RL':
    o=bpy.data.objects['DRV_Slide_'+s]; mc=next(m for m in o.modifiers if m.type=='MESH_CACHE'); X=rd(bpy.path.abspath(mc.filepath)); B=rd(bpy.path.abspath(next(m for m in bpy.data.objects['DRV_Belt_sho'+s].modifiers if m.type=='MESH_CACHE').filepath)); T=len(X)
    # frame of the slide: x along the bars, y along the strap, z out of the cloth
    x=X[:,192:240].mean(1)-X[:,144:192].mean(1); x/=np.linalg.norm(x,axis=1,keepdims=True); y=X[:,0:48].mean(1)-X[:,96:144].mean(1); y-=(y*x).sum(1,keepdims=True)*x; y/=np.linalg.norm(y,axis=1,keepdims=True); z=np.cross(x,y); c=X.mean(1); d=B-c[:,None]; 
    near=(np.abs(np.einsum('tni,ti->tn',d[:1],x[:1]))<.03)&(np.abs(np.einsum('tni,ti->tn',d[:1],y[:1]))<.030); k=np.where(near[0])[0]; h=np.einsum('tni,ti->tn',d[:,k],z)          # height of the webbing under the frame
    side=np.sign(np.median((c-np.array([-.362,.05,.6]))@np.array([0,1,0]) *0+ np.einsum('ti,i->t',z,np.array([0,1,.35])))); z=z*side; h=h*side; top=np.percentile(h,99.5,axis=1); lift=np.maximum(top+.0030+.0006,.0); lift=np.convolve(np.pad(lift,6,mode='edge'),np.ones(13)/13,'valid'); print('SLIDE',s,'webbing reaches mm over the middle of the frame: %.1f..%.1f, lifted %.1f..%.1f'%(top.min()*1000,top.max()*1000,lift.min()*1000,lift.max()*1000),'width of the strap mm',round(float(np.ptp(np.einsum('ni,i->n',d[0,k],x[0]))*1000),1))
    Y=X+(z*lift[:,None])[:,None]; p=CD+'DRV_Slide_%s.pc2'%s; wr(p,Y); mc.filepath='//driver_cache/v21/DRV_Slide_%s.pc2'%s; o.data.vertices.foreach_set('co',Y[0].astype(np.float32).ravel())
    # loop: comes up between top and middle bar, lies over the middle bar, dives down again
    hw=.0232; ts=np.linspace(-1,1,41); r=.0040; prof=[]
    for t in ts:
        a=t*.0118; b=np.clip(1-(np.abs(a)/.0118)**2.6,0,1); prof.append((a,b))
    prof=np.array(prof); V=[]; F=[]; UVv=[]; nw=9
    for th in (0,1):
        for i,(a,b) in enumerate(prof):
            for j in range(nw): u=(j/(nw-1)*2-1); e=1-.10*max(0,abs(u)-.8)/.2; V.append((u*hw,a,b*e,th)); UVv.append((.5+.5*u,.5+a/.05))
    V=np.array(V); n=len(prof)*nw
    for i in range(len(prof)-1):
        for j in range(nw-1): q=[i*nw+j,i*nw+j+1,(i+1)*nw+j+1,(i+1)*nw+j]; F.append(q); F.append([n+w for w in q[::-1]])
    for i in range(len(prof)-1):
        for j in (0,nw-1): q=[i*nw+j,(i+1)*nw+j,n+(i+1)*nw+j,n+i*nw+j]; F.append(q if j else q[::-1])
    base=lift-.0030-.0014                                         # just under the bars
    crown=lift+.0032                                              # over the middle bar
    L=np.empty((T,len(V),3)); 
    for t in range(T): zz=base[t]-.0012+(crown[t]-base[t]+.0012)*V[:,2]+.0013*(1-V[:,3])*(0.35+.65*V[:,2]); L[t]=c[t]+V[:,:1]*x[t]+V[:,1:2]*y[t]+zz[:,None]*z[t]
    p=CD+'DRV_Slide_loop_%s.pc2'%s; wr(p,L); me=bpy.data.meshes.new('DRV_Slide_loop_'+s); me.from_pydata(L[0].tolist(),[],F); uvl=me.uv_layers.new(name='UV'); 
    # stripes of the strap run on over the loop: its map from (x, y) of the slide, fitted on the face that lies up
    bw=bpy.data.objects['DRV_Belt_sho'+s].data; co=B[0]; pts=[]; ks=set(k.tolist())
    for f_ in bw.polygons:
        vv=list(f_.vertices)
        if all(q in ks for q in vv):
            e=np.cross(co[vv[1]]-co[vv[0]],co[vv[2]]-co[vv[0]]); e/=np.linalg.norm(e)+1e-15
            if e@z[0]>.8: pts+=[(((co[bw.loops[l].vertex_index]-c[0])@x[0]),((co[bw.loops[l].vertex_index]-c[0])@y[0]),*bw.uv_layers[0].data[l].uv) for l in f_.loop_indices]
    pts=np.array(pts); Am=np.linalg.lstsq(np.c_[pts[:,:2],np.ones(len(pts))],pts[:,2:],rcond=None)[0]; print('LOOP',s,'map from',len(pts),'corners, error',np.abs(np.c_[pts[:,:2],np.ones(len(pts))]@Am-pts[:,2:]).max().round(4))
    arc=np.r_[0,np.cumsum(np.hypot(np.diff(prof[:,0]),np.diff(prof[:,1])*.0062))]; arc-=arc[len(arc)//2]
    for l in me.loops: q_=V[l.vertex_index]; i_=(l.vertex_index%n)//nw; uvl.data[l.index].uv=(np.array([q_[0],arc[i_],1.0])@Am).tolist()
    me.polygons.foreach_set('use_smooth',np.ones(len(me.polygons),bool)); me.materials.append(bpy.data.objects['DRV_Belt_sho'+s].data.materials[0]); q=bpy.data.objects.new('DRV_Slide_loop_'+s,me); o.users_collection[0].objects.link(q); m=q.modifiers.new(mc.name,'MESH_CACHE'); m.cache_format='PC2'; m.filepath='//driver_cache/v21/DRV_Slide_loop_%s.pc2'%s
    for k_ in ('interpolation','time_mode','play_mode','deform_mode','frame_start','frame_scale','forward_axis','up_axis'): setattr(m,k_,getattr(mc,k_))
