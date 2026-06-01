include(FetchContent)

set(kvpager_download_dir "")
if(DEFINED ENV{KVPAGER_CACHE})
  set(kvpager_download_dir DOWNLOAD_DIR "$ENV{KVPAGER_CACHE}/downloads")
endif()
