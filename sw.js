
// JADED Platform Service Worker - Enhanced PWA Support
// iOS Native App Experience - Digitális ujjlenyomat: JADED_FINGERPRINT_2025_iOS_PWA_v3

const CACHE_NAME = 'jaded-platform-ios-v3';
const STATIC_CACHE = 'jaded-static-v3';
const DYNAMIC_CACHE = 'jaded-dynamic-v3';

// Static resources to cache immediately
const STATIC_ASSETS = [
  '/',
  '/index.html',
  '/sw.js'
];

// Network-first resources (API calls, dynamic content)
const NETWORK_FIRST = [
  '/api/',
  '/health'
];

// Cache-first resources (fonts, icons)
const CACHE_FIRST = [
  'https://fonts.googleapis.com/',
  'https://cdnjs.cloudflare.com/',
  'https://cdn.jsdelivr.net/'
];

// Install event - cache static assets
self.addEventListener('install', event => {
  event.waitUntil(
    Promise.all([
      caches.open(STATIC_CACHE).then(cache => cache.addAll(STATIC_ASSETS)),
      self.skipWaiting()
    ])
  );
});

// Activate event - clean up old caches
self.addEventListener('activate', event => {
  event.waitUntil(
    Promise.all([
      caches.keys().then(cacheNames => {
        return Promise.all(
          cacheNames.map(cacheName => {
            if (!cacheName.includes('jaded-') || !cacheName.includes('v3')) {
              return caches.delete(cacheName);
            }
          })
        );
      }),
      self.clients.claim()
    ])
  );
});

// Fetch event - smart caching strategy
self.addEventListener('fetch', event => {
  const { request } = event;
  const url = new URL(request.url);
  
  // Skip non-GET requests
  if (request.method !== 'GET') return;
  
  // Handle API requests (Network First)
  if (NETWORK_FIRST.some(pattern => url.pathname.startsWith(pattern))) {
    event.respondWith(networkFirstStrategy(request));
    return;
  }
  
  // Handle external resources (Cache First)  
  if (CACHE_FIRST.some(pattern => url.href.startsWith(pattern))) {
    event.respondWith(cacheFirstStrategy(request));
    return;
  }
  
  // Handle static assets and HTML (Stale While Revalidate)
  event.respondWith(staleWhileRevalidateStrategy(request));
});

// Network First Strategy - for API calls
async function networkFirstStrategy(request) {
  try {
    const networkResponse = await fetch(request);
    if (networkResponse.ok) {
      const cache = await caches.open(DYNAMIC_CACHE);
      cache.put(request, networkResponse.clone());
    }
    return networkResponse;
  } catch (error) {
    const cachedResponse = await caches.match(request);
    if (cachedResponse) {
      return cachedResponse;
    }
    return new Response('Offline - Service Unavailable', {
      status: 503,
      statusText: 'Service Unavailable'
    });
  }
}

// Cache First Strategy - for external resources
async function cacheFirstStrategy(request) {
  const cachedResponse = await caches.match(request);
  if (cachedResponse) {
    return cachedResponse;
  }
  
  try {
    const networkResponse = await fetch(request);
    if (networkResponse.ok) {
      const cache = await caches.open(STATIC_CACHE);
      cache.put(request, networkResponse.clone());
    }
    return networkResponse;
  } catch (error) {
    return new Response('Resource not available', {
      status: 404,
      statusText: 'Not Found'
    });
  }
}

// Stale While Revalidate - for HTML and static assets
async function staleWhileRevalidateStrategy(request) {
  const cache = await caches.open(STATIC_CACHE);
  const cachedResponse = await cache.match(request);
  
  const fetchPromise = fetch(request).then(networkResponse => {
    if (networkResponse.ok) {
      cache.put(request, networkResponse.clone());
    }
    return networkResponse;
  }).catch(() => null);
  
  return cachedResponse || await fetchPromise || new Response('Offline', {
    status: 503,
    statusText: 'Service Unavailable'
  });
}

// Background sync for failed requests
self.addEventListener('sync', event => {
  if (event.tag === 'background-sync') {
    event.waitUntil(doBackgroundSync());
  }
});

async function doBackgroundSync() {
  // Handle offline message queue if needed
  console.log('Background sync triggered');
}

// Handle push notifications (for future use)
self.addEventListener('push', event => {
  if (!event.data) return;
  
  const options = {
    body: event.data.text(),
    icon: '/icon-192.png',
    badge: '/icon-96.png',
    tag: 'jaded-notification',
    renotify: true
  };
  
  event.waitUntil(
    self.registration.showNotification('JADED Platform', options)
  );
});

// Handle notification clicks
self.addEventListener('notificationclick', event => {
  event.notification.close();
  event.waitUntil(
    clients.openWindow('/')
  );
});
