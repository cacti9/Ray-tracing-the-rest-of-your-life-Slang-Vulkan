implementing rt;

public typealias vec3 = precision_type3;
public typealias point3 = precision_type3;
public typealias color = precision_type3;

uint wangHash(uint seed) {
  seed = (seed ^ 61u) ^ (seed >> 16);
  seed *= 9u;
  seed = seed ^ (seed >> 4);
  seed *= 0x27d4eb2du;
  seed = seed ^ (seed >> 15);
  return seed;
}
public precision_type random(inout uint rngState) {
  rngState = wangHash(rngState);
  return rngState / 4294967296.0;
}
public precision_type random(inout uint rngState, precision_type min, precision_type max) {
  return min + (max - min) * random(rngState);
}
public vec3 sample_square(inout uint rngState) {
  // Returns the vector to a random point in the [-.5,-.5]-[+.5,+.5] unit square.
  return vec3(random(rngState) - 0.5, random(rngState) - 0.5, 0);
}
public vec3 random3(inout uint rngState) {
  return vec3(random(rngState), random(rngState), random(rngState));
}
public vec3 random3(inout uint rngState, precision_type min, precision_type max) {
  return vec3(random(rngState,min,max), random(rngState,min,max), random(rngState,min,max));
}
public vec3 random_unit_vector(inout uint rngState) {
  while (true) {
    vec3 p = random3(rngState, -1,1);
    precision_type lensq = dot(p,p);
    if (1e-8 < lensq && lensq <= 1)
      return p / sqrt(lensq);
  }
}
public vec3 random_in_unit_disk(inout uint rngState) {
  while (true) {
    vec3 p = { random(rngState, -1, 1), random(rngState, -1, 1), 0 };
      if (dot(p, p) < 1)
        return p;
  }
}
public vec3 random_on_hemisphere(inout uint rngState, const vec3 normal) {
  vec3 on_unit_sphere = random_unit_vector(rngState);
  if (dot(on_unit_sphere, normal) > 0.0) // In the same hemisphere as the normal
    return on_unit_sphere;
  else
    return -on_unit_sphere;
}

public vec3 random_cosine_direction(inout uint rngState) {
  precision_type r1 = random(rngState);
  precision_type r2 = random(rngState);

  precision_type phi = 2.0 * PI * r1;
  precision_type x = cos(phi) * sqrt(r2);
  precision_type y = sin(phi) * sqrt(r2);
  precision_type z = sqrt(1.0 - r2);

  return vec3(x, y, z);
}

public vec3 random_to_sphere(inout uint rngState, precision_type radius, precision_type distance_squared) {
  precision_type r1 = random(rngState);
  precision_type r2 = random(rngState);
  precision_type z = 1.0 + r2 * (sqrt(1.0 - radius * radius / distance_squared) - 1.0);

  precision_type phi = 2.0 * PI * r1;
  precision_type x = cos(phi) * sqrt(1.0 - z * z);
  precision_type y = sin(phi) * sqrt(1.0 - z * z);

  return vec3(x, y, z);
}

public struct Onb {
  public vec3 axis0;
  public vec3 axis1;
  public vec3 axis2;

  public static Onb from_w(vec3 n) {
    Onb basis;
    basis.axis2 = normalize(n);
    vec3 a = abs(basis.axis2.x) > 0.9 ? vec3(0, 1, 0) : vec3(1, 0, 0);
    basis.axis1 = normalize(cross(basis.axis2, a));
    basis.axis0 = cross(basis.axis2, basis.axis1);
    return basis;
  }

  public vec3 w() {
    return axis2;
  }

  public vec3 transform(vec3 v) {
    return (v.x * axis0) + (v.y * axis1) + (v.z * axis2);
  }
}

public bool near_zero(precision_type3 v) {
    const precision_type s = 1e-8;
    return all(abs(v) < s);
}

public vec3 reflect(const vec3 v, const vec3 n) {
  return v - 2*dot(v,n)*n;
}

public vec3 refract(const vec3 uv, const vec3 n, precision_type etai_over_etat) {
  precision_type cos_theta = min(dot(-uv, n), 1.0);
  vec3 r_out_perp =  etai_over_etat * (uv + cos_theta*n);
  vec3 r_out_parallel = -sqrt(abs(1.0 - dot(r_out_perp,r_out_perp))) * n;
  return r_out_perp + r_out_parallel;
}
