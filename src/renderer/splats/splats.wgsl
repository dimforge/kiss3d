struct Frame {view:mat4x4<f32>,projection:mat4x4<f32>,viewport:vec4<f32>,settings:vec4<f32>}
@group(0) @binding(0) var<uniform> frame:Frame;
struct Input {
    @location(0) mean:vec4<f32>,
    @location(1) covariance0:vec4<f32>,
    @location(2) covariance1:vec4<f32>,
    @location(3) covariance2:vec4<f32>,
    @location(4) color:vec4<f32>,
}
struct Output {
    @builtin(position) position:vec4<f32>,
    @location(0) sigma:vec2<f32>,
    @location(1) color:vec4<f32>,
}
@vertex fn vs_main(v:Input,@builtin(vertex_index) index:u32)->Output {
    let quad=array<vec2<f32>,6>(vec2(-1.0,-1.0),vec2(1.0,-1.0),vec2(1.0,1.0),vec2(-1.0,-1.0),vec2(1.0,1.0),vec2(-1.0,1.0));
    let camera=frame.view*v.mean;let clip=frame.projection*camera;
    let rotation=mat3x3<f32>(frame.view[0].xyz,frame.view[1].xyz,frame.view[2].xyz);
    let covariance=rotation*mat3x3<f32>(v.covariance0.xyz,v.covariance1.xyz,v.covariance2.xyz)*transpose(rotation);
    // Homogeneous-projection derivative. Bound its evaluation point outside a
    // 1.3-NDC guard band: a distant off-screen mean close to the eye must not
    // acquire a huge linearized footprint from x/z or y/z. The actual projected
    // mean stays unchanged; support can still enter from outside the viewport.
    // In-view derivatives remain exact, including off-axis cameras. Orthographic
    // projection is unchanged because its homogeneous denominator has pw = 0.
    let pw=vec3(frame.projection[0].w,frame.projection[1].w,frame.projection[2].w);
    let px=vec3(frame.projection[0].x,frame.projection[1].x,frame.projection[2].x);
    let py=vec3(frame.projection[0].y,frame.projection[1].y,frame.projection[2].y);
    let derivative_ndc=clamp(clip.xy/clip.w,vec2(-1.3),vec2(1.3));
    let jx=(px-pw*derivative_ndc.x)/clip.w*(frame.viewport.x*0.5);
    let jy=(py-pw*derivative_ndc.y)/clip.w*(-frame.viewport.y*0.5);
    let a=dot(jx,covariance*jx)+frame.settings.y;
    let b=dot(jx,covariance*jy);
    let c=dot(jy,covariance*jy)+frame.settings.y;
    let middle=(a+c)*0.5;let radius=sqrt(max(0.0,(a-c)*(a-c)*0.25+b*b));
    let eigen1=max(1e-8,middle+radius);let eigen2=max(1e-8,middle-radius);
    var axis=vec2<f32>(1.0,0.0);
    if abs(b)>1e-8 {axis=normalize(vec2(b,eigen1-a));} else if c>a {axis=vec2(0.0,1.0);}
    let sigma=quad[index]*frame.settings.x;
    let pixel_offset=axis*(sqrt(eigen1)*sigma.x)+vec2(-axis.y,axis.x)*(sqrt(eigen2)*sigma.y);
    let ndc_offset=pixel_offset*vec2(2.0/frame.viewport.x,-2.0/frame.viewport.y);
    var out:Output;out.position=clip+vec4(ndc_offset*clip.w,0.0,0.0);out.sigma=sigma;out.color=v.color;return out;
}
fn opacity(v:Output)->f32 {
    let exponent=dot(v.sigma,v.sigma);
    if exponent>frame.settings.x*frame.settings.x {return 0.0;}
    let alpha=min(0.999,v.color.a*exp(-0.5*exponent));
    if alpha<frame.settings.z {return 0.0;}
    return alpha;
}
@fragment fn fs_main(v:Output)->@location(0) vec4<f32> {
    let alpha=opacity(v);if alpha==0.0 {discard;}
    return vec4(v.color.rgb*alpha,alpha);
}
@fragment fn fs_coverage(v:Output)->@location(0) vec4<f32> {
    let alpha=opacity(v);if alpha==0.0 {discard;}
    return vec4(alpha,0.0,0.0,alpha);
}
