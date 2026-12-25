"""Orthographic EGL renderer. A depth filter is used for free surfaces only."""

import moderngl as gl
import numpy as np
from PIL import Image

V = """#version 430
uniform mat3 basis;
uniform vec3 center;
uniform vec3 scale;
uniform float diam;
in vec3 pos;
in vec3 rgb;
in vec3 bary;
out vec3 col;
out vec3 xyz;
out vec3 b;
void main(){
 vec3 p=basis*(pos-center);
 gl_Position=vec4(p*scale,1);
 gl_PointSize=diam;
 col=rgb; xyz=p; b=bary;
}
"""
F = """#version 430
uniform int style;
uniform float wire;
uniform float diam;
uniform float zscale;
in vec3 col;
in vec3 xyz;
in vec3 b;
layout(location=0) out vec4 base;
layout(location=1) out vec4 norm;
void main(){
 vec3 c=col;
 vec3 n=vec3(0,0,1);
 float z=gl_FragCoord.z;
 if(style<0) {n=normalize(b); if(n.z<0)n=-n;} else if(style>0) {
  vec2 d=gl_PointCoord*2.-1.;
  if(dot(d,d)>1.) discard;
  n=vec3(d.x,-d.y,sqrt(1.-dot(d,d)));
  z-=n.z*diam*zscale*.5;
 } else {
  n=normalize(cross(dFdx(xyz),dFdy(xyz)));
  if(n.z<0) n=-n;
  vec3 e=smoothstep(vec3(.0), fwidth(b)*1.55,b);
  c*=1.-wire*(1.-min(min(e.x,e.y),e.z));
 }
 gl_FragDepth=z;
 base=vec4(c,z);
 norm=vec4(n,style);
}
"""
FULL = """#version 430
out vec2 uv;
void main(){
 vec2 p=vec2((gl_VertexID<<1)&2,gl_VertexID&2);
 uv=p; gl_Position=vec4(p*2.-1.,0,1);
}
"""
FILTER = """#version 430
uniform sampler2D src;
uniform sampler2D normal;
uniform vec2 dir;
uniform float px;
uniform float radius;
in vec2 uv;
out vec4 final;
void main(){
 vec4 p=texture(src,uv);
 if(texture(normal,uv).a<1.5){final=p; return;}
 float total=1., s=0.;
 for(int i=-9;i<=9;i++) {
   if(i==0)continue;
   vec2 u=uv+dir*float(i)*radius/9.;
   float dz=texture(src,u).a-p.a;
   float d=dz/(px*radius);
   float w=exp(-.024*float(i*i)-d*d*.8);
   s+=w*dz;total+=w;
 }
 final=vec4(p.rgb,p.a+s/total);
}
"""
POST = """#version 430
uniform sampler2D src;
uniform sampler2D normal;
uniform float px;
uniform float floorY;
uniform float yaw;
uniform float elev;
uniform float span;
uniform float floorDepth;
uniform vec2 resolution;
in vec2 uv;
out vec4 final;
float depth(vec2 u){return texture(src,u).a;}
float hash(vec2 p){return fract(52.982*fract(dot(p,vec2(.06711056,.00583715))));}
void main(){
 vec4 p=texture(src,uv),a=texture(normal,uv);
 vec2 xy=(uv-.5)*resolution;
 vec2 dx=vec2(1./resolution.x,0),dy=vec2(0,1./resolution.y);
 vec3 c=p.rgb, n=a.xyz;
 float z=p.a;
 float grain=hash(gl_FragCoord.xy);
 if (z>=.9999){
  c=mix(vec3(.080,.115,.161),vec3(.037,.060,.094),uv.y);
  c+=.055*(1.-smoothstep(.0,.8,length(uv-.5)));
  if(floorY<10. && uv.y<floorY){
   float v=(floorY-uv.y)*resolution.y;
   float y=(v-floorDepth)*.05/max(.04,sin(elev));
   vec2 world=mat2(cos(yaw),sin(yaw),-sin(yaw),cos(yaw))*vec2(xy.x*.05,-y);
   vec2 grid=world*400./resolution.x;
   vec2 lines=abs(fract(grid-.5)-.5)/fwidth(grid);
   float h=min(lines.x,lines.y);
   c+=vec3(.036,.05,.065)*(.45+.5*exp(-v/160.));
   c+=.08*(1.-smoothstep(.0,1.3,h))*min(1.,v/22.);
   c+=.085*exp(-v*.36);
  }
  final=vec4(c+(grain-.5)*.012,1);return;
 }
 float ao=0.;
 for(int i=0;i<16;i++){
   float b=2.39996*float(i)+grain;
   float r=3.+float(i)*2.4;
   float dz=(z-depth(uv+vec2(cos(b),sin(b))*r/resolution))/px;
   ao+=smoothstep(1.,10.,dz)*(1.-smoothstep(10.,100.,dz));
 }
 if(a.a>1.5){
    vec2 g=vec2(depth(uv+dx)-depth(uv-dx),depth(uv+dy)-depth(uv-dy))/(2.*px);
    n=normalize(vec3(clamp(g,vec2(-8),vec2(8)),1));
 }
 vec3 l=normalize(vec3(-.48,.75,.52));
 float diffuse=dot(l,n);
 float rim=pow(1.-max(0.,n.z),2.);
 float spec=max(0.,dot(n,normalize(l+vec3(0,0,1))));
 float other=max(0.,dot(n,normalize(vec3(.8,.5,.2))));
 if((a.a>1.5&&a.a<2.5)||a.a< -1.5){
  // Blue scattering and two elongated reflections on the reconstructed surface.
  vec3 r=reflect(vec3(0,0,-1),n);
  float glint=smoothstep(.66,.76,r.y)*(1.-smoothstep(.87,.96,r.y));
  c=mix(vec3(.004,.24,.51),vec3(.20,.84,.98),.5+.46*diffuse);
  c+=vec3(.47,.43,.34)*rim+.6*pow(spec,55.)+.34*glint;
  c+=.22*pow(other,9.);
 } else {
  c=c*(.68+.36*diffuse+.10*n.y)+.13*pow(spec,22.)+.10*other+.19*rim;
  if(a.a>2.5)c+=.035*(grain-.5);
 }
 c*=1.-.025*ao;
 final=vec4(c+(grain-.5)*.013,1);
}
"""


class View:
    def __init__(self, ctx, w, h, ss=2):
        self.ctx = ctx
        self.w = w
        self.h = h
        self.ss = ss
        self.size = (w * ss, h * ss)
        self.g = ctx.program(vertex_shader=V, fragment_shader=F)
        self.tex = [ctx.texture(self.size, 4, dtype="f4") for i in range(2)]
        self.n = ctx.texture(self.size, 4, dtype="f2")
        for t in self.tex + [self.n]:
            t.repeat_x = t.repeat_y = False
        self.main = ctx.framebuffer(
            [self.tex[0], self.n], ctx.depth_renderbuffer(self.size)
        )
        self.tmp = [ctx.framebuffer([t]) for t in self.tex]
        self.end = ctx.simple_framebuffer(self.size)
        self.post = ctx.program(vertex_shader=FULL, fragment_shader=POST)
        self.filt = ctx.program(vertex_shader=FULL, fragment_shader=FILTER)
        self.screen = ctx.vertex_array(self.post, [])
        self.blur = ctx.vertex_array(self.filt, [])
        for p in [self.post, self.filt]:
            p["normal"] = 1
            p["src"] = 0
            p["px"] = 0.25 / self.size[0]
        self.post["resolution"] = self.size
        self.buf = ctx.buffer(reserve=128)
        self.vao = ctx.vertex_array(
            self.g, [(self.buf, "3f 3f 3f", "pos", "rgb", "bary")]
        )

    def camera(self, center, width, yaw=0, elev=0, ground=None):
        self.center = np.asarray(center)
        self.width = width
        phi, th = np.radians([yaw, elev])
        c, s = np.cos(phi), np.sin(phi)
        a, b = np.cos(th), np.sin(th)
        self.basis = np.array([[c, s, 0], [-s * b, c * b, a], [s * a, -c * a, b]])
        self.g["basis"].write(self.basis.T.copy().astype("f4"))
        self.g["scale"] = (2 / width, 2 * self.w / self.h / width, -0.5 / width)
        self.g["center"] = tuple(center)
        self.g["zscale"] = 0.25 / self.size[0]
        self.post["yaw"] = float(phi)
        self.post["elev"] = float(th)
        floor = (
            0
            if ground is None
            else 0.5
            + (ground - center[2]) / width * a * self.w / self.h
            + 0.47 * b * self.w / self.h
        )
        self.post["floorY"] = float(floor)
        self.post["floorDepth"] = float(0.47 * b * self.size[0])
        self.ctx.enable_only(gl.DEPTH_TEST | gl.PROGRAM_POINT_SIZE)
        self.main.use()
        self.main.clear(0, 0, 0, 1, depth=1)
        self.radius = 0
        return self

    def project(self, q):
        return (np.asarray(q) - self.center) @ self.basis[:2].T * [
            1,
            -1,
        ] * self.w / self.width + [self.w / 2, self.h / 2]

    def render(self, arr, style, diam, wire):
        data = np.ascontiguousarray(arr, dtype="f4")
        if data.nbytes > self.buf.size:
            self.buf.orphan(data.nbytes)
        self.buf.write(data)
        self.g["style"] = style
        self.g["diam"] = diam
        self.g["wire"] = wire
        self.vao.render(
            gl.POINTS if style > 0 else gl.TRIANGLES, vertices=data.size // 9
        )

    def mesh(self, q, face, color, wire=0):
        tri = q[face]
        arr = np.empty((*tri.shape[:2], 9), "f")
        arr[:, :, :3] = tri
        arr[:, :, 3:6] = np.array(color).reshape(-1, 1, 3)
        arr[:, :, 6:] = np.eye(3)
        self.render(arr, 0, 1.0, wire)

    def surface(self, q, dx, color, fluid=False):
        from scipy.ndimage import gaussian_filter
        from skimage.measure import marching_cubes

        h = dx * (0.63 if fluid else 0.48)
        # Deposit the original particles using cloud-in-cell. No particle correction.
        origin = np.floor(q.min(0) / h) * h - h * 9
        pts = (q - origin) / h
        idx = pts.astype("i")
        shape = idx.max(0) + 10
        density = np.zeros(shape, dtype="f")
        for off in np.ndindex(2, 2, 2):
            np.add.at(
                density,
                tuple((idx + off).T),
                np.prod(1 - np.abs(pts - idx - off), axis=1),
            )
        d = gaussian_filter(density, 1.86 if not fluid else 1.35)
        iso = (h / dx) ** 3 * 0.5
        if fluid:
            # A narrower second kernel retains the isolated splashes.
            d = np.maximum(d, 0.48 * gaussian_filter(density, 0.745))
            iso = (h / dx) ** 3 * 0.235
        vertices, faces, normals, _ = marching_cubes(d, level=iso)
        arr = np.empty((len(faces), 3, 9), "f")
        arr[:, :, :3] = (vertices * h + origin)[faces]
        arr[:, :, 3:6] = color
        arr[:, :, 6:] = normals[faces] @ self.basis.T
        self.render(arr, -2 if fluid else -1, 1.0, 0)

    def particles(self, q, r, color=(0.1, 0.64, 1), style=1):
        d = 2 * r * self.size[0] / self.width
        if style > 1:
            self.radius = max(self.radius, d * 0.56)
        arr = np.zeros((len(q), 9), "f")
        arr[:, :3] = q
        arr[:, 3:6] = color
        self.render(arr, style, float(d), 0.0)

    def image(self):
        self.ctx.disable(gl.DEPTH_TEST)
        self.n.use(1)
        if self.radius:
            self.filt["radius"] = min(18.0, self.radius)
            for i in range(4):
                k = i % 2
                self.tmp[1 - k].use()
                self.tex[k].use(0)
                self.filt["dir"] = (
                    (0.0, 1 / self.size[1]) if k else (1 / self.size[0], 0.0)
                )
                self.blur.render(vertices=3)
        self.tex[0].use(0)
        self.end.use()
        self.screen.render(vertices=3)
        im = Image.frombytes("RGB", self.size, self.end.read()).transpose(
            Image.Transpose.FLIP_TOP_BOTTOM
        )
        if self.ss > 1:
            im = im.resize((self.w, self.h), Image.Resampling.BOX)
        return im
