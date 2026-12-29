// Lets the app open without a connection. The closet itself is in IndexedDB and is never touched here.
const CACHE = 'my-closet-app';
addEventListener('install', e => e.waitUntil(caches.open(CACHE).then(c => c.addAll(['./', 'manifest.json', 'icon-180.png', 'icon-192.png', 'icon-512.png'])).then(() => skipWaiting())));
addEventListener('activate', e => e.waitUntil(clients.claim()));
addEventListener('fetch', e => {
  const {origin, pathname} = new URL(e.request.url);
  if (e.request.method !== 'GET') return;
  // The clean-up library has its version in the URL, so a cached copy never goes stale.
  if (origin === 'https://cdn.jsdelivr.net') e.respondWith(caches.match(e.request).then(hit => hit || load(e.request)));
  // App files: newest version when online, saved copy when not.
  else if (origin === location.origin && pathname.startsWith(new URL(registration.scope).pathname))
    e.respondWith(load(e.request).catch(async err => await caches.match(e.request, {ignoreSearch: true}) || Promise.reject(err)));
});
async function load(request) {
  const response = await fetch(request);
  if (response.ok) { const copy = response.clone(); caches.open(CACHE).then(c => c.put(request, copy)).catch(() => {}); }
  return response;
}
