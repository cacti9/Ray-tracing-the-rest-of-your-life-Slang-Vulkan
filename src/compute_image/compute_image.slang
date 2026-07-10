import rt;

struct UniformBuffer {
  precision_type4 pixel00_loc;
  precision_type4 pixel_delta_u;
  precision_type4 pixel_delta_v;
  precision_type4 camera_center;
  precision_type4 defocus_disk_u;
  precision_type4 defocus_disk_v;
  precision_type4 background;
  uint2 renderExtent;
  uint hittable_count;
  uint max_depth;
  uint samples_per_pixel;
  float defocus_angle;
  uint iter_count;
  uint rndSeed;
  uint light_count;
};
[[vk::binding(0, 0)]] ConstantBuffer<UniformBuffer> ubo;

[[vk::binding(1, 0)]] RWStructuredBuffer<uint> pixels;
[[vk::binding(2, 0)]] StructuredBuffer<Hittable> the_world;
[[vk::binding(3, 0)]] StructuredBuffer<Material> the_world_mat;
[[vk::binding(4, 0)]] StructuredBuffer<Texture> the_textures;
[[vk::binding(5, 0)]] Texture2D<float4> image_textures[MAX_IMAGE_TEXTURES];
[[vk::binding(6, 0)]] SamplerState image_sampler;
[[vk::binding(7, 0)]] StructuredBuffer<Perlin> the_perlins;
[[vk::binding(8, 0)]] RWStructuredBuffer<float> acc_pixels;
[[vk::binding(9, 0)]] StructuredBuffer<uint> light_indices;

color ray_color(inout uint rngState, ray r, uint maxDepth) {
  TextureContext texture_context = { the_textures, image_textures, image_sampler, the_perlins };
  color path_weight = color(1.0);
  color accumulated = color(0.0);

  hit_record rec;
  ScatterRecord srec;
  for (uint depth = 0; depth < maxDepth; depth++) {

    if (hit(the_world, ubo.hittable_count, rngState, r, interval( 0.001, INF ), rec)) {
      Material material = the_world_mat[rec.material_index];
      color from_emission = path_weight * material.emitted(texture_context, r, rec, rec.u, rec.v, rec.p);
      accumulated += from_emission;

      if (material.scatter(texture_context, rngState, r, rec, srec)) { // 1. hit an object with reflective material
        if (srec.skip_pdf) {
          path_weight *= srec.attenuation;
          r = srec.skip_pdf_ray;
          continue;
        }

        PdfRecord light_pdf = PdfRecord::hittable_list(rec.p);
        vec3 direction;
        precision_type generated_pdf_value;
        if (ubo.light_count == 0) {
          direction = pdf_generate(srec.pdf, the_world, light_indices, ubo.light_count, rngState);
          generated_pdf_value = pdf_value(srec.pdf, the_world, light_indices, ubo.light_count, direction);
        } else {
          direction = mixture_pdf_generate(light_pdf, srec.pdf, the_world, light_indices, ubo.light_count, rngState);
          generated_pdf_value = mixture_pdf_value(light_pdf, srec.pdf, the_world, light_indices, ubo.light_count, direction);
        }

        ray scattered = ray(rec.p, direction, r.tm);
        precision_type scattering_pdf = material.scattering_pdf(r, rec, scattered);
        path_weight *= srec.attenuation * scattering_pdf / generated_pdf_value;
        r = scattered;
      } else { // 2. hit an object, but does not reflect. mostly light emitting material
        return accumulated;
      }
    } else { // 3. hit the background
      color from_background = path_weight * ubo.background.rgb;
      return accumulated + from_background;
    }
  }

  return accumulated;
}

point3 defocus_disk_sample(inout uint rngState) {
  point3 p = random_in_unit_disk(rngState);
  return ubo.camera_center.rgb + (p.r * ubo.defocus_disk_u.rgb) + (p[1] * ubo.defocus_disk_v.rgb);
}
ray get_ray(inout uint rngState, uint i, uint j) {
  vec3 offset = sample_square(rngState);
  point3 pixel_sample = ubo.pixel00_loc.rgb
                      + ((i + offset.x) * ubo.pixel_delta_u.rgb)
                      + ((j + offset.y) * ubo.pixel_delta_v.rgb);

  point3 ray_origin = (ubo.defocus_angle <= 0.) ? ubo.camera_center.rgb : defocus_disk_sample(rngState);
  vec3 ray_direction = pixel_sample - ray_origin;
  precision_type ray_time = random(rngState);

  return ray(ray_origin, ray_direction, ray_time);
}

vec3 sample_square_stratified(inout uint rngState, uint s_i, uint s_j, precision_type recip_sqrt_spp) {
  precision_type px = ((s_i + random(rngState)) * recip_sqrt_spp) - 0.5;
  precision_type py = ((s_j + random(rngState)) * recip_sqrt_spp) - 0.5;
  return vec3(px, py, 0);
}

ray get_ray(inout uint rngState, uint i, uint j, uint s_i, uint s_j, precision_type recip_sqrt_spp) {
  vec3 offset = sample_square_stratified(rngState, s_i, s_j, recip_sqrt_spp);
  point3 pixel_sample = ubo.pixel00_loc.rgb
                      + ((i + offset.x) * ubo.pixel_delta_u.rgb)
                      + ((j + offset.y) * ubo.pixel_delta_v.rgb);

  point3 ray_origin = (ubo.defocus_angle <= 0.) ? ubo.camera_center.rgb : defocus_disk_sample(rngState);
  vec3 ray_direction = pixel_sample - ray_origin;
  precision_type ray_time = random(rngState);

  return ray(ray_origin, ray_direction, ray_time);
}

[shader("compute")]
[numthreads(16, 16, 1)]
void compMain(uint3 threadId: SV_DispatchThreadID) {
  uint width = ubo.renderExtent.x;
  uint height = ubo.renderExtent.y;
  uint max_depth = ubo.max_depth;
  uint sqrt_spp = max(uint(sqrt(float(ubo.samples_per_pixel))), 1u);
  uint sample_count = sqrt_spp * sqrt_spp;
  precision_type recip_sqrt_spp = 1.0 / precision_type(sqrt_spp);
  precision_type samples_per_pixel = precision_type(sample_count);
  if (threadId.x >= width || threadId.y >= height) {
    return;
  }

  point3 camera_center = ubo.camera_center.rgb;
  vec3 pixel_delta_u = ubo.pixel_delta_u.rgb;
  vec3 pixel_delta_v = ubo.pixel_delta_v.rgb;
  point3 pixel00_loc = ubo.pixel00_loc.rgb;

  point3 pixel_center = pixel00_loc + (threadId.x * pixel_delta_u) + (threadId.y * pixel_delta_v);
  vec3 ray_direction = pixel_center - camera_center;
  ray r = { camera_center, ray_direction };

  color pixel_color = { 0. };
  uint i = threadId.y * width + threadId.x;
  uint rngState = i + ubo.rndSeed;
  for (uint s_j = 0; s_j < sqrt_spp; s_j++) {
    for (uint s_i = 0; s_i < sqrt_spp; s_i++) {
      ray r = get_ray(rngState, threadId.x, threadId.y, s_i, s_j, recip_sqrt_spp);
      pixel_color += ray_color(rngState, r, max_depth);
    }
  }
  acc_pixels[i*3] += pixel_color.r;
  acc_pixels[i*3+1] += pixel_color.g;
  acc_pixels[i*3+2] += pixel_color.b;
  pixel_color.r = acc_pixels[i*3] / ubo.iter_count;
  pixel_color.g = acc_pixels[i*3+1] / ubo.iter_count;
  pixel_color.b = acc_pixels[i*3+2] / ubo.iter_count;
  pixels[threadId.y * width + threadId.x] = precision_type3_to_packed_uint(pixel_color, samples_per_pixel);
}
