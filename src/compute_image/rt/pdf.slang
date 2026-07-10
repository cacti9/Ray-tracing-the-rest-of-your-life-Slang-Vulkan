implementing rt;

public enum PdfType {
  Sphere,
  Cosine,
  HittableList,
};

public struct PdfRecord {
  public PdfType type;
  public point3 origin;
  public vec3 w;

  public static PdfRecord sphere() {
    PdfRecord pdf;
    pdf.type = PdfType::Sphere;
    pdf.origin = point3(0, 0, 0);
    pdf.w = vec3(0, 0, 1);
    return pdf;
  }

  public static PdfRecord cosine(vec3 w) {
    PdfRecord pdf;
    pdf.type = PdfType::Cosine;
    pdf.origin = point3(0, 0, 0);
    pdf.w = w;
    return pdf;
  }

  public static PdfRecord hittable_list(point3 origin) {
    PdfRecord pdf;
    pdf.type = PdfType::HittableList;
    pdf.origin = origin;
    pdf.w = vec3(0, 0, 1);
    return pdf;
  }
}

public precision_type pdf_value(
  PdfRecord pdf,
  StructuredBuffer<Hittable> world,
  StructuredBuffer<uint> light_indices,
  uint light_count,
  vec3 direction) {
  switch (pdf.type) {
  case PdfType::Sphere:
    return 1.0 / (4.0 * PI);
  case PdfType::Cosine:
    {
      Onb uvw = Onb::from_w(pdf.w);
      precision_type cosine_theta = dot(normalize(direction), uvw.w());
      return max(0.0, cosine_theta / PI);
    }
  case PdfType::HittableList:
    {
      if (light_count == 0)
        return 0.0;

      precision_type weight = 1.0 / precision_type(light_count);
      precision_type sum = 0.0;
      for (uint i = 0; i < light_count; i++)
        sum += weight * hittable_pdf_value(world, light_indices[i], pdf.origin, direction);
      return sum;
    }
  default:
    return 0.0;
  }
}

public vec3 pdf_generate(
  PdfRecord pdf,
  StructuredBuffer<Hittable> world,
  StructuredBuffer<uint> light_indices,
  uint light_count,
  inout uint rngState) {
  switch (pdf.type) {
  case PdfType::Sphere:
    return random_unit_vector(rngState);
  case PdfType::Cosine:
    {
      Onb uvw = Onb::from_w(pdf.w);
      return uvw.transform(random_cosine_direction(rngState));
    }
  case PdfType::HittableList:
    {
      if (light_count == 0)
        return vec3(1, 0, 0);

      uint light_offset = min(uint(random(rngState) * precision_type(light_count)), light_count - 1);
      return hittable_random(world, light_indices[light_offset], pdf.origin, rngState);
    }
  default:
    return vec3(1, 0, 0);
  }
}

public precision_type mixture_pdf_value(
  PdfRecord p0,
  PdfRecord p1,
  StructuredBuffer<Hittable> world,
  StructuredBuffer<uint> light_indices,
  uint light_count,
  vec3 direction) {
  return 0.5 * pdf_value(p0, world, light_indices, light_count, direction)
       + 0.5 * pdf_value(p1, world, light_indices, light_count, direction);
}

public vec3 mixture_pdf_generate(
  PdfRecord p0,
  PdfRecord p1,
  StructuredBuffer<Hittable> world,
  StructuredBuffer<uint> light_indices,
  uint light_count,
  inout uint rngState) {
  if (random(rngState) < 0.5)
    return pdf_generate(p0, world, light_indices, light_count, rngState);
  return pdf_generate(p1, world, light_indices, light_count, rngState);
}
