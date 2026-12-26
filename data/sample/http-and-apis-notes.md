# HTTP and APIs Notes

HTTP is a request and response protocol where a client sends a request to a server and the server replies with a response. Each request has a method such as GET or POST, a path identifying the resource, headers carrying metadata, and sometimes a body. HTTP itself is stateless, so each request must carry whatever information the server needs, such as an authentication token.

The GET method reads a resource and should not change server state, which makes it safe to retry and cache. The POST method creates a new resource or triggers an action and is not assumed safe to repeat. PUT replaces a resource completely, PATCH changes part of a resource, and DELETE removes a resource.

Status codes summarise the outcome of a request in three digits. Codes starting with 2 mean success, such as 200 for OK and 201 for a created resource. Codes starting with 4 mean the client made an error, such as 404 when a resource is not found and 401 when authentication is missing or invalid. Codes starting with 5 mean the server failed, such as 500 for an internal error.

REST is an architectural style for APIs built around resources identified by URLs and manipulated with the standard HTTP methods. A REST endpoint such as slash users slash 42 names one user resource rather than an action. Keeping URLs as nouns and methods as verbs makes an API predictable for other developers.

JSON is the most common body format for web APIs because it maps naturally onto objects, arrays, and primitive values in most languages. The Content-Type header tells the receiver how to interpret the body, for example application json. Sending a body whose format disagrees with its Content-Type header is a frequent integration bug.

Caching stores a copy of a response so later requests can be answered without contacting the origin server again. Cache-Control headers state how long a response may be reused and whether shared caches may store it. Caching speeds up reads and reduces server load, but stale cached data is the price when the underlying resource changes.

Authentication proves who the caller is, while authorization decides what that caller is allowed to do. An API key identifies an application, whereas a bearer token usually represents a signed in user session. Checking authentication without checking authorization lets any logged in user reach data that is not theirs.

Pagination splits a long list response into pages so one request does not return ten thousand records at once. Cursor based pagination uses an opaque marker for the last seen item and stays stable when new items are inserted at the front. Offset pagination is simpler but can skip or repeat items when the list changes between page requests.

Rate limiting caps how many requests a client may make in a time window and protects a server from abuse or accidental loops. When a client exceeds the limit, the server replies with status 429 and often a Retry-After header saying when to try again. Well behaved clients back off exponentially instead of retrying immediately.
