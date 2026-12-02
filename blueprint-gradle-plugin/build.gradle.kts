// The reference materializer for cartridge blueprints (spec: SKaiNET-cartridge, blueprints.adoc).
// Gradle plugin id: sk.ainet.cartridge.blueprint
import java.util.Properties

plugins {
    `kotlin-dsl`
    // Keep in step with `kotlin` in gradle/libs.versions.toml — a plugins block cannot read the
    // catalog, so these two literals are the third place the version lives.
    kotlin("jvm") version "2.4.21"
    kotlin("plugin.serialization") version "2.4.21"
    `java-gradle-plugin`
    // Same literal as `vanniktech-mavenPublish` in gradle/libs.versions.toml.
    id("com.vanniktech.maven.publish") version "0.37.0"
}

// This is an included build: it does not see the repository's gradle.properties, so the release
// version and the POM entries are read from that file — one place for every published module.
val releaseProperties = Properties().apply {
    rootDir.resolve("../gradle.properties").inputStream().use { load(it) }
}
fun releaseProperty(name: String): String =
    providers.gradleProperty(name).orNull ?: releaseProperties.getProperty(name) ?: error("$name is not set")

group = "sk.ainet.cartridge"
version = releaseProperty("VERSION_NAME")

dependencies {
    implementation(libs.kotlinx.serialization.json)
    implementation(libs.optimumcode.json.schema.validator)
    // Dog food: sources are fetched with SKaiNET's own data-source module (hf://, https, file, sha256, cache).
    implementation(libs.skainet.data.source)
    implementation(libs.kotlinx.coroutines.core)
    // skainet-data-source exposes kotlinx.io.Source in its public API but declares kotlinx-io as `implementation`
    // (upstream: should be `api`), so a consumer has to add it to compile against openSource()/copyTo().
    implementation(libs.kotlinx.io.core)

    testImplementation(kotlin("test"))
}

kotlin {
    compilerOptions {
        jvmTarget.set(org.jetbrains.kotlin.gradle.dsl.JvmTarget.JVM_21)
    }
}

tasks.withType<JavaCompile>().configureEach {
    options.release.set(21)
}

gradlePlugin {
    plugins {
        register("cartridgeBlueprint") {
            id = "sk.ainet.cartridge.blueprint"
            implementationClass = "sk.ainet.cartridge.blueprint.gradle.BlueprintPlugin"
            displayName = "SKaiNET cartridge blueprint materializer"
            description = "Materializes a cartridge blueprint against a profile into a signed pack_dir."
        }
    }
}

// Maven Central: sk.ainet.cartridge:blueprint-gradle-plugin plus the plugin marker
// sk.ainet.cartridge.blueprint:sk.ainet.cartridge.blueprint.gradle.plugin, so a build applies the
// materializer with `id("sk.ainet.cartridge.blueprint") version "<release>"` and mavenCentral() in
// pluginManagement. A version tag push publishes it (.github/workflows/publish.yml).
mavenPublishing {
    coordinates(group.toString(), "blueprint-gradle-plugin", version.toString())
    publishToMavenCentral(automaticRelease = releaseProperty("mavenCentralAutomaticPublishing").toBoolean())
    // The dry run passes -PsignAllPublications=false: it has no key.
    if (releaseProperty("signAllPublications").toBoolean()) signAllPublications()
    pom {
        name.set("SKaiNET cartridge blueprint materializer")
        description.set(
            "Gradle plugin sk.ainet.cartridge.blueprint: materializes a cartridge blueprint against a " +
                "profile into a signed pack_dir",
        )
        url.set(releaseProperty("POM_URL"))
        licenses {
            license {
                name.set(releaseProperty("POM_LICENCE_NAME"))
                url.set(releaseProperty("POM_LICENCE_URL"))
                distribution.set(releaseProperty("POM_LICENCE_DIST"))
            }
        }
        developers {
            developer {
                id.set(releaseProperty("POM_DEVELOPER_ID"))
                name.set(releaseProperty("POM_DEVELOPER_NAME"))
                url.set(releaseProperty("POM_DEVELOPER_URL"))
            }
        }
        scm {
            url.set(releaseProperty("POM_SCM_URL"))
            connection.set(releaseProperty("POM_SCM_CONNECTION"))
            developerConnection.set(releaseProperty("POM_SCM_DEV_CONNECTION"))
        }
    }
}

// Functional tests run real Gradle builds (TestKit) against a synthetic blueprint.
val functionalTest: SourceSet by sourceSets.creating
gradlePlugin.testSourceSets(functionalTest)
configurations[functionalTest.implementationConfigurationName].extendsFrom(configurations.implementation.get(), configurations.testImplementation.get())
dependencies {
    // The synthetic-blueprint fixture is shared with the unit tests.
    functionalTest.implementationConfigurationName(sourceSets.main.get().output)
    functionalTest.implementationConfigurationName(sourceSets.test.get().output)
}

val functionalTestTask = tasks.register<Test>("functionalTest") {
    description = "Runs the TestKit functional tests."
    group = "verification"
    testClassesDirs = functionalTest.output.classesDirs
    classpath = functionalTest.runtimeClasspath
    useJUnitPlatform()
}

tasks.test {
    useJUnitPlatform()
}

tasks.check {
    dependsOn(functionalTestTask)
}
