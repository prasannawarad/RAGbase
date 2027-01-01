// Headers that are the same for every response (pages, API, static files). The Content-Security-Policy is
// not here: it needs a fresh nonce per request, so src/middleware.ts sets it.
const securityHeaders = [
  { key: "X-Content-Type-Options", value: "nosniff" },
  { key: "Referrer-Policy", value: "strict-origin-when-cross-origin" },
  { key: "X-Frame-Options", value: "DENY" },
  { key: "Permissions-Policy", value: "camera=(), microphone=(), geolocation=(), payment=(), usb=()" },
  // Production only: on localhost it would force https for every other project on the machine.
  // No includeSubDomains/preload: this app cannot vouch for sibling subdomains of a custom domain.
  ...(process.env.NODE_ENV === "production"
    ? [{ key: "Strict-Transport-Security", value: "max-age=63072000" }]
    : []),
];

/** @type {import('next').NextConfig} */
const nextConfig = {
  poweredByHeader: false,
  headers: async () => [{ source: "/:path*", headers: securityHeaders }],
  // Recharts + React 19: ensure Recharts is transpiled in the client bundle.
  // Fixes runtime webpack crashes like: "__webpack_modules__[moduleId] is not a function".
  transpilePackages: ["recharts"],
  output: "standalone",
  webpack: (config) => {
    config.watchOptions = {
      poll: 1000,
      aggregateTimeout: 300,
    };
    return config;
  },
};

module.exports = nextConfig;
