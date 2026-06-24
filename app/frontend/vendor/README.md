Local browser runtime files for the no-build-step frontend.

Sources:
- react.production.min.js: https://unpkg.com/react@18.3.1/umd/react.production.min.js
- react-dom.production.min.js: https://unpkg.com/react-dom@18.3.1/umd/react-dom.production.min.js
- babel.min.js: https://unpkg.com/@babel/standalone@7.24.7/babel.min.js

These are served by FastAPI StaticFiles so the UI can start without fetching CDN assets at runtime.
