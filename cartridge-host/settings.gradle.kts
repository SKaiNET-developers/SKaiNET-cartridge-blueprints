// The host side of a cartridge: what a program needs to check a pack and to call it.
//
//   cartridge-pack      reads and verifies a pack (schemas, digests, signatures). JVM 21. The materializer plugin uses it.
//   cartridge-host-jvm  loads a verified pack's runtime library and calls it through the Runtime ABI (java.lang.foreign, JVM 22+).
//   retrieval-host-sample  a small program over a retrieval pack; not published.
//
// An included build of the repository (settings.gradle.kts) and of blueprint-gradle-plugin, which depends on cartridge-pack.
pluginManagement {
    repositories {
        gradlePluginPortal()
        mavenCentral()
    }
}

dependencyResolutionManagement {
    repositories {
        mavenCentral()
    }
    versionCatalogs {
        create("libs") {
            from(files("../gradle/libs.versions.toml"))
        }
    }
}

rootProject.name = "cartridge-host"

include(":cartridge-pack")
include(":cartridge-host-jvm")
include(":retrieval-host-sample")
