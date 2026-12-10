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

rootProject.name = "blueprint-gradle-plugin"

// cartridge-pack (pack reading and verification) is built from source next door; a release publishes both at one version.
includeBuild("../cartridge-host")
