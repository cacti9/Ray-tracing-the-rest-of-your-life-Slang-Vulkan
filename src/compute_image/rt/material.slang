implementing rt;

public struct ScatterRecord {
  public color attenuation;
  public PdfRecord pdf;
  public bool skip_pdf;
  public ray skip_pdf_ray;
}

internal interface material {
  bool scatter(
    TextureContext texture_context,
    inout uint rngState,
    const ray r_in,
    const hit_record rec,
    out ScatterRecord srec
  );
}

public enum MaterialType {
  Lambertian,
  Metal,
  Dielectric,
  DiffuseLight,
  Isotropic,
};

public static const uint MATERIAL_DATA_SIZE = RT_PRECISION_IS_DOUBLE ? 8 : 4;
public struct Material : material {
  public MaterialType type; // 32bit
  public uint[MATERIAL_DATA_SIZE] data;

  public color emitted(TextureContext texture_context, const ray r_in, const hit_record rec, precision_type u, precision_type v, point3 p) {
    switch (type) {
    case MaterialType::DiffuseLight:
      DiffuseLight light = reinterpret<DiffuseLight>(data);
      return light.emitted(texture_context, r_in, rec, u, v, p);
    default:
      return color(0.0);
    }
  }

  public bool scatter(
    TextureContext texture_context,
    inout uint rngState,
    const ray r_in,
    const hit_record rec,
    out ScatterRecord srec
  ) {
    switch (type) {
    case MaterialType::Lambertian:
      Lambertian l= reinterpret<Lambertian>(data);
      return l.scatter(texture_context, rngState, r_in, rec, srec);
    case MaterialType::Metal:
      Metal m = reinterpret<Metal>(data);
      return m.scatter(texture_context, rngState, r_in, rec, srec);
    case MaterialType::Dielectric:
      Dielectric d = reinterpret<Dielectric>(data);
      return d.scatter(texture_context, rngState, r_in, rec, srec);
    case MaterialType::DiffuseLight:
      srec.attenuation = color(0.0);
      srec.pdf = PdfRecord::sphere();
      srec.skip_pdf = false;
      srec.skip_pdf_ray = ray(rec.p, rec.normal, r_in.tm);
      return false;
    case MaterialType::Isotropic:
      Isotropic i = reinterpret<Isotropic>(data);
      return i.scatter(texture_context, rngState, r_in, rec, srec);
    default:
      srec.attenuation = color(0.0);
      srec.pdf = PdfRecord::sphere();
      srec.skip_pdf = false;
      srec.skip_pdf_ray = ray(rec.p, rec.normal, r_in.tm);
      return false; // idk
    }
  }

  public precision_type scattering_pdf(const ray r_in, const hit_record rec, const ray scattered) {
    switch (type) {
    case MaterialType::Lambertian:
      Lambertian l = reinterpret<Lambertian>(data);
      return l.scattering_pdf(r_in, rec, scattered);
    case MaterialType::Isotropic:
      Isotropic i = reinterpret<Isotropic>(data);
      return i.scattering_pdf(r_in, rec, scattered);
    default:
      return 0.0;
    }
  }
}

public struct Lambertian : material {
  public uint texture_index;

  bool scatter(
    TextureContext texture_context,
    inout uint rngState,
    const ray r_in,
    const hit_record rec,
    out ScatterRecord srec
  ) {
    srec.attenuation = texture_value(texture_context, texture_index, rec.u, rec.v, rec.p);
    srec.pdf = PdfRecord::cosine(rec.normal);
    srec.skip_pdf = false;
    srec.skip_pdf_ray = ray(rec.p, rec.normal, r_in.tm);
    return true;
  }

  precision_type scattering_pdf(const ray r_in, const hit_record rec, const ray scattered) {
    precision_type cos_theta = dot(rec.normal, normalize(scattered.dir));
    return cos_theta < 0.0 ? 0.0 : cos_theta / PI;
  }
}

public struct Metal : material {
  public color albedo;
  public precision_type fuzz;

  bool scatter(
    TextureContext texture_context,
    inout uint rngState,
    const ray r_in,
    const hit_record rec,
    out ScatterRecord srec
  ) {
    vec3 reflected = reflect(r_in.dir, rec.normal);
    reflected = normalize(reflected) + (fuzz * random_unit_vector(rngState));
    srec.attenuation = albedo;
    srec.pdf = PdfRecord::sphere();
    srec.skip_pdf = true;
    srec.skip_pdf_ray = ray(rec.p, reflected, r_in.tm);
    return (dot(srec.skip_pdf_ray.dir, rec.normal) > 0);
  }
}

public struct Dielectric : material {
  public precision_type refraction_index;

  bool scatter(
    TextureContext texture_context,
    inout uint rngState,
    const ray r_in,
    const hit_record rec,
    out ScatterRecord srec
  ) {
    srec.attenuation = color(1.0, 1.0, 1.0);
    srec.pdf = PdfRecord::sphere();
    srec.skip_pdf = true;
    precision_type ri = rec.front_face ? (1.0/refraction_index) : refraction_index;

    vec3 unit_direction = normalize(r_in.dir);
    precision_type cos_theta = min(dot(-unit_direction, rec.normal), 1.0);
    precision_type sin_theta = sqrt(1.0 - cos_theta*cos_theta);

    bool cannot_refract = ri * sin_theta > 1.0;
    vec3 direction;

    if (cannot_refract || reflectance(cos_theta, ri) > random(rngState))
      direction = reflect(unit_direction, rec.normal);
    else
      direction = refract(unit_direction, rec.normal, ri);

    srec.skip_pdf_ray = ray(rec.p, direction, r_in.tm);
    return true;
  }

  static precision_type reflectance(precision_type cosine, precision_type refraction_index) {
    // Use Schlick's approximation for reflectance.
    precision_type r0 = (1 - refraction_index) / (1 + refraction_index);
    r0 = r0*r0;
    precision_type x = 1 - cosine;
    precision_type x2 = x * x;
    return r0 + (1-r0) * x2 * x2 * x;
  }
}

public struct DiffuseLight : material {
  public uint texture_index;

  color emitted(TextureContext texture_context, const ray r_in, const hit_record rec, precision_type u, precision_type v, point3 p) {
    if (!rec.front_face)
      return color(0.0);
    return texture_value(texture_context, texture_index, u, v, p);
  }

  bool scatter(
    TextureContext texture_context,
    inout uint rngState,
    const ray r_in,
    const hit_record rec,
    out ScatterRecord srec
  ) {
    srec.attenuation = color(0.0);
    srec.pdf = PdfRecord::sphere();
    srec.skip_pdf = false;
    srec.skip_pdf_ray = ray(rec.p, rec.normal, r_in.tm);
    return false;
  }
}

public struct Isotropic : material {
  public uint texture_index;

  bool scatter(
    TextureContext texture_context,
    inout uint rngState,
    const ray r_in,
    const hit_record rec,
    out ScatterRecord srec
  ) {
    srec.attenuation = texture_value(texture_context, texture_index, rec.u, rec.v, rec.p);
    srec.pdf = PdfRecord::sphere();
    srec.skip_pdf = false;
    srec.skip_pdf_ray = ray(rec.p, random_unit_vector(rngState), r_in.tm);
    return true;
  }

  precision_type scattering_pdf(const ray r_in, const hit_record rec, const ray scattered) {
    return 1.0 / (4.0 * PI);
  }
}
