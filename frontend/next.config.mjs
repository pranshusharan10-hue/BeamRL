export default {
  output: "export",
  devIndicators: false,
  images: { unoptimized: true },
  poweredByHeader: false,
  outputFileTracingRoot: process.cwd(),
  webpack(config, { dev }) {
    // Never reuse a compiled public API origin across static builds.
    if (!dev) config.cache = false;
    return config;
  },
};
