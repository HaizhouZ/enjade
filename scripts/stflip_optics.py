"""Anisotropic ellipsoid front depth plus an independent optical thickness pass."""

import numpy as np
from film_view import FULL, POST, View, gl
from scipy.spatial import cKDTree

VERT = """#version 430
uniform float px;
uniform vec2 size;
in vec3 p;
in vec3 diag;
in vec3 off;
flat out mat3 Q;
flat out float extent;
flat out float depth;
void main(){
 Q=mat3(diag.x,off.x,off.y,off.x,diag.y,off.z,off.y,off.z,diag.z);
 extent=ceil(px*1.8)+1.;
 gl_PointSize=2.*extent;
 gl_Position=vec4(2.*p.xy/size,-.5*p.z/size.x,1);
 depth=p.z;
}
"""
FRAG = """#version 430
uniform vec2 size;
uniform float px;
uniform int thick;
flat in mat3 Q;
flat in float extent;
flat in float depth;
layout(location=0) out vec4 base;
layout(location=1) out vec4 normal;
void main(){
 vec2 xy=(gl_PointCoord*2.-1.)*vec2(1,-1)*extent/px;
 float b=dot(xy,Q[2].xy);
 float d=b*b-Q[2].z*(dot(xy,(Q*vec3(xy,0)).xy)-1.);
 if(d<=0.) discard;
 float z=(-b+sqrt(d))/Q[2].z;
 float height=.5-.25*(depth+z*px)/size.x;
 gl_FragDepth=height;
 base=thick==1?vec4(2.*sqrt(d)/Q[2].z*px*sqrt(determinant(Q))*.2387324146,0,0,0):vec4(.06,.43,.64,height);
 normal=vec4(normalize(Q*vec3(xy,z)),2.);
}
"""
OPTICS = """  vec3 ray=vec3(0.,0.,-1.);
  vec3 r=reflect(ray,n);
  vec3 t=refract(ray,n,1./1.333);
  float fresnel=.02037+.97963*pow(1.-clamp(n.z,0.,1.),5.);
  // Optical distance in metres. EWA splats are volume normalized.
  float dist=texture(thickness,uv).x*metres/max(.65,-t.z);
  vec3 attenuation=exp(-dist*vec3(32.,10.,5.));
  vec2 pos=xy*metres+t.xy*dist;
  vec2 grid=abs(fract(pos/.023+.5)-.5);
  float stripe=1.-smoothstep(.007,.039,min(grid.x,grid.y));
  vec3 back=mix(vec3(.19,.38,.50),vec3(.79,.91,.95),smoothstep(-.24,.15,t.y+.3*n.y));
  back+=stripe*.09;
  vec3 transmitted=back*attenuation+vec3(.015,.39,.56)*(1.-attenuation);
  vec3 env=mix(vec3(.035,.095,.16),vec3(.84,.97,1.),smoothstep(-.35,.55,r.y));
  float band=smoothstep(.52,.61,r.y)*(1.-smoothstep(.81,.89,r.y));
  float light=pow(max(0.,dot(r,normalize(vec3(-.4,.67,.57)))),22.);
  env+=band*vec3(1.5,1.55,1.6)+light*4.;
  c=mix(transmitted,env,fresnel)+.22*band+.25*light+.15*rim;
"""


class WaterView(View):
    def __init__(self, ctx, w, h, ss=2):
        super().__init__(ctx, w, h, ss)
        self.length = ctx.texture(self.size, 1, dtype="f4")
        self.length.repeat_x = self.length.repeat_y = False
        self.fbo = ctx.framebuffer([self.length])
        self.water = ctx.program(vertex_shader=VERT, fragment_shader=FRAG)
        self.splats = ctx.vertex_array(
            self.water, [(self.buf, "3f 3f 3f", "p", "diag", "off")]
        )
        code = (
            POST[: POST.index("  // Blue")]
            + OPTICS
            + POST[POST.index(" } else {\n  c=c*") :]
        )
        code = code.replace(
            "uniform sampler2D src;",
            "uniform sampler2D src,thickness;uniform float metres;",
        )
        self.post = ctx.program(vertex_shader=FULL, fragment_shader=code)
        self.screen = ctx.vertex_array(self.post, [])
        self.post["normal"] = 1
        self.post["thickness"] = 2
        self.post["px"] = 0.25 / self.size[0]
        self.post["resolution"] = self.size
        self.previous = None

    def fluid(self, q, dp):
        # Local covariance controls only shape, never the centre of a particle.
        # Transport the tensor with the material ID to reduce eigenframe noise.
        d, ids = cKDTree(q).query(q, k=min(18, len(q)))
        d, ids = d.reshape(len(q), -1), ids.reshape(len(q), -1)
        weight = np.maximum(0, 1 - (d / (2.25 * dp)) ** 2) ** 3
        support = weight.sum(1)
        weight /= support[:, None]
        diff = (q[ids] - q[:, None]) / dp
        diff -= np.einsum("nk,nkj->nj", weight, diff)[:, None]
        cov = diff.transpose(0, 2, 1) @ (diff * weight[..., None])
        cov += np.eye(3) * 0.10
        if self.previous is not None and len(self.previous) == len(cov):
            cov = 0.34 * self.previous + 0.66 * cov
        self.previous = cov
        v, b = np.linalg.eigh(cov)
        radius = np.sqrt(v)
        radius = np.clip(radius / np.cbrt(np.prod(radius, 1))[:, None], 0.64, 1.52)
        scale = 0.62 + 0.30 * np.clip((support - 1) / 3, 0, 1)
        radius *= scale[:, None]
        basis = self.basis @ b
        Q = (basis / (radius[:, None, :] ** 2)) @ basis.transpose(0, 2, 1)
        pixels = self.size[0] / self.width
        data = np.column_stack(
            (
                (q - self.center) @ self.basis.T * pixels,
                Q.diagonal(axis1=1, axis2=2),
                Q[:, 0, 1],
                Q[:, 0, 2],
                Q[:, 1, 2],
            )
        ).astype("f")
        if data.nbytes > self.buf.size:
            self.buf.orphan(data.nbytes)
        self.buf.write(data)
        self.water["size"] = self.size
        self.water["px"] = dp * pixels
        self.water["thick"] = 0
        self.splats.render(gl.POINTS, vertices=len(q))
        self.fbo.use()
        self.fbo.clear()
        self.ctx.enable_only(gl.PROGRAM_POINT_SIZE | gl.BLEND)
        self.ctx.blend_func = gl.ONE, gl.ONE
        self.water["thick"] = 1
        self.splats.render(gl.POINTS, vertices=len(q))
        self.ctx.enable_only(gl.PROGRAM_POINT_SIZE | gl.DEPTH_TEST)
        self.length.use(2)
        self.main.use()
        self.radius = dp * pixels * 1.34

    def image(self):
        self.post["metres"] = self.width / self.size[0]
        return super().image()
